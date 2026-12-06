# BÁO CÁO TIẾN ĐỘ LUẬN VĂN THẠC SĨ — KỲ #2

**Học viên:** Huỳnh Phi Long — MSSV 25010137  
**Đề tài:** Thích nghi liên kết mô hình phân đoạn ảnh X-quang ngực giữa các bệnh viện khi không có dữ liệu nguồn  
**GVHD chính:** TS. Huỳnh Văn Đặng  
**Thời gian báo cáo:** 28/10/2026–01/12/2026  
**Ngày cập nhật số liệu:** 01/12/2026  
**Giai đoạn theo kế hoạch:** Tuần 9/35, đầu Giai đoạn 3

## 1. Tóm tắt tiến độ

Trong kỳ này, em đã chuyển từ thử nghiệm ban đầu sang các thí nghiệm có seed cố định để kết quả giữa các cấu hình có thể so sánh đáng tin cậy hơn. Bộ so sánh gồm bốn cách thích nghi trên hai bệnh viện đích: thích nghi riêng từng bệnh viện (E1), FedAvg cơ bản (E2), cơ chế giảm mức đóng góp của cập nhật đáng ngờ (E4) và cơ chế gán trọng số mềm (E5). Mỗi cấu hình được chạy 5 seed, 5 vòng.

Kết quả chính đáng chú ý là E4 đạt Dice trung bình 88,2 điểm ở vòng 5, cao hơn E2 3,1 điểm; khoảng tin cậy 95% của chênh lệch này không chứa 0. Tuy nhiên, đây mới là kết quả trên cấu hình 5 vòng và 5 seed, nên cần được xác nhận thêm trước khi xem là kết luận ổn định.

Riêng E2, em đã mở rộng thí nghiệm lên 15 vòng và 10 seed (đủ 150/150 vòng). Dice trung bình hai bệnh viện đích giảm 11,70 điểm từ vòng có kết quả cao nhất đến vòng 15; khoảng tin cậy 95% là [6,13; 17,27] điểm. Kết quả đáp ứng tiêu chí H1 đã đặt ra cho hiện tượng suy giảm trong chuỗi E2. Tuy vậy, hiện chưa thể kết luận FedAvg là nguyên nhân của suy giảm, vì E1 chưa có thí nghiệm đối chứng 15 vòng với cùng seed.

H2 và H3 chưa đạt theo tiêu chí đã nêu trong đề cương. Các kết quả này được giữ nguyên, không điều chỉnh cách tính sau khi xem số liệu. Nhìn chung, tiến độ thực nghiệm đã sang Giai đoạn 3; ưu tiên tiếp theo là chạy E1 đối chứng 15 vòng và hoàn thiện các thí nghiệm còn thiếu.

## 2. Mục tiêu của kỳ báo cáo

| Mục tiêu | Kết quả trong kỳ |
|---|---|
| Cố định seed để so sánh các lần chạy | Hoàn thành cho các thí nghiệm E1/E2/E4/E5 được báo cáo |
| So sánh thích nghi cục bộ, FedAvg và hai cách điều chỉnh tổng hợp | Hoàn thành bộ so sánh 5 seed × 5 vòng |
| Kiểm tra H1 trên chuỗi FedAvg dài hơn | Hoàn thành E2 với 10 seed × 15 vòng |
| Đánh giá chỉ số top2/ρ và cơ chế guard | Đã phân tích; H2 chưa đạt theo định nghĩa leave-one-out |
| Đánh giá cơ chế gán trọng số mềm E5 | Đã có kết quả E5 v2; H3 chưa đạt |
| Hoàn thiện các thí nghiệm còn lại và tách nguyên nhân suy giảm | Chưa hoàn thành; cần E1 15 vòng và E3 FedProx trên đúng cấu hình hai client |

## 3. Công việc đã thực hiện

### 3.1. Chuẩn hóa thiết kế thí nghiệm

- Dùng Shenzhen để huấn luyện mô hình nguồn E0 và theo dõi mức giảm hiệu năng trên miền nguồn; Shenzhen không tham gia các vòng học liên kết.
- Hai bệnh viện đích (client) là JSRT và Montgomery. Dữ liệu thích nghi tại client không dùng nhãn; nhãn tập kiểm thử chỉ dùng để đánh giá kết quả.
- Cố định seed cho các lần chạy trong bộ so sánh để giảm ảnh hưởng của tính ngẫu nhiên.
- Dùng Dice trung bình của JSRT và Montgomery làm chỉ số chính. Điểm Dice trong các bảng được nhân 100; ví dụ 0,85 được ghi là 85 điểm.

### 3.2. Chạy bộ so sánh E1/E2/E4/E5

Đã chạy bốn cấu hình trên 2 client, mỗi cấu hình 5 seed và 5 vòng:

- **E1 — Local:** mỗi client tự thích nghi mô hình của mình, không gộp mô hình giữa các client.
- **E2 — FedAvg:** các client thích nghi riêng, máy chủ lấy trung bình có trọng số của các cập nhật.
- **E4 — Hard guard:** có thể giảm hoặc từ chối mức đóng góp của một cập nhật theo quy tắc guard.
- **E5 — Soft weighting:** điều chỉnh trọng số đóng góp theo mức tin cậy; cập nhật không bị loại cứng.

### 3.3. Mở rộng thí nghiệm H1

Đã chạy E2 đủ 15 vòng cho từng seed từ 0 đến 9, tổng cộng 150 vòng. Các tệp kết quả đều ghi nhận đủ 15 vòng. Mức giảm được tính riêng cho từng seed rồi mới tổng hợp và tính khoảng tin cậy.

### 3.4. Phân tích H2, H3 và rà soát tài liệu

Đã đánh giá khả năng của chỉ số ρ trong việc nhận diện client có ảnh hưởng xấu đến mô hình toàn cục, đồng thời xem xét một số chỉ số hình dạng mặt nạ như tín hiệu khám phá. Em cũng rà soát các nghiên cứu FedAvg, TT-SFUDA, TENT và SAR để diễn giải thận trọng hiện tượng thích nghi theo thời gian. Các nghiên cứu liên quan cung cấp bối cảnh, không thay thế thí nghiệm đối chứng của đề tài.

## 4. Kết quả và so sánh định lượng

### 4.1. Mốc mô hình nguồn và cận trên

| Mô hình/mốc | Dice Shenzhen | Dice JSRT | Dice Montgomery | Dice TB hai miền đích | Ý nghĩa |
|---|---:|---:|---:|---:|---|
| E0 — mô hình nguồn | 92,5 | 84,3 | 62,1 | 73,2 | Huấn luyện trên Shenzhen; dùng làm điểm xuất phát |
| E6 — cận trên có nhãn | 92,7 | 95,8 | 93,2 | 94,5 | Huấn luyện có nhãn trên cả ba miền; chỉ 1 seed |

E6 là mốc tham khảo có sử dụng nhãn ở cả ba miền, không phải phương pháp có thể triển khai trong tình huống không có nhãn tại bệnh viện đích. Vì E6 hiện mới có 1 seed, các chỉ số chuẩn hóa theo E6 cần được xem là tham khảo.

### 4.2. So sánh bốn cấu hình ở vòng 5

Các số Dice là **điểm phần trăm**. Với E1/E2/E4/E5, dạng “trung bình ± sai số” là trung bình ± nửa độ rộng khoảng tin cậy 95% giữa 5 seed, không phải độ lệch chuẩn.

| Cấu hình | Dice TB JSRT + Montgomery | Dice thấp nhất giữa hai miền | Dice Shenzhen ở V5 | Mức giảm Shenzhen so với E0 | G | Client bị loại |
|---|---:|---:|---:|---:|---:|---:|
| E1 — Local | 85,8 ± 5,1 | 80,4 ± 9,1 | 65,8 ± 6,1 | 26,6 điểm | 0,59 | 0/50 |
| E2 — FedAvg | 85,2 ± 2,5 | 82,6 ± 1,6 | 71,9 ± 6,3 | 20,5 điểm | 0,56 | 0/50 |
| E4 — Hard guard | **88,2 ± 1,0** | **86,6 ± 1,8** | 72,3 ± 3,9 | 20,1 điểm | **0,71** | 12/50 |
| E5 — Soft weighting | 85,4 ± 4,7 | 82,8 ± 5,0 | 69,8 ± 11,1 | 22,7 điểm | 0,57 | 0/50 |

**Cách đọc bảng:** E4 có Dice trung bình và Dice thấp nhất tốt nhất trong bộ so sánh 5 vòng. Nhưng E4 cũng giảm mức đóng góp của một số cập nhật (12/50 lượt client), nên cần kiểm tra thêm liệu lợi ích đến từ việc chọn đúng client hay chỉ từ việc giảm cường độ cập nhật. Cả bốn cấu hình đều giảm điểm trên Shenzhen so với E0; mức giảm khoảng 20–27 điểm cho thấy có hiện tượng quên miền nguồn.

**G** là chỉ số so sánh vị trí của kết quả giữa mô hình nguồn E0 và mốc có nhãn E6; giá trị lớn hơn nghĩa là gần E6 hơn theo công thức của đề cương. Đây không phải phần trăm cải thiện trực tiếp.

### 4.3. Chênh lệch ghép cặp giữa các cấu hình

Mỗi chênh lệch được tính trên cùng seed để so sánh công bằng. Dạng “±” là nửa độ rộng khoảng tin cậy 95%. “Có” ở cột cuối nghĩa là khoảng tin cậy không chứa 0.

| So sánh (cấu hình thứ nhất trừ thứ hai) | Chênh lệch Dice TB ở V5 | KTC 95% có chứa 0? | Diễn giải |
|---|---:|---|---|
| E2 − E1 | −0,7 ± 4,6 điểm | Có | Chưa thấy khác biệt rõ giữa FedAvg và thích nghi cục bộ |
| E4 − E1 | +2,4 ± 4,6 điểm | Có | E4 cao hơn về trung bình, nhưng bằng chứng chưa đủ rõ |
| E5 − E1 | −0,4 ± 6,5 điểm | Có | Chưa thấy khác biệt rõ |
| E4 − E2 | **+3,1 ± 2,7 điểm** | **Không** | E4 cao hơn E2 trong bộ thí nghiệm này |
| E5 − E2 | +0,3 ± 2,7 điểm | Có | E5 gần như tương đương E2 |
| E5 − E4 | −2,8 ± 4,9 điểm | Có | Chưa đủ bằng chứng khẳng định khác biệt ổn định |

Chênh lệch E4–E2 là kết quả đáng chú ý nhất của bộ 5 vòng. Tuy nhiên, chưa nên kết luận cơ chế guard đã nhận diện đúng cập nhật xấu: E4 có thể cải thiện nhờ giảm mức cập nhật nói chung. Cần thêm phân tích và thí nghiệm đối chứng.

### 4.4. H1 — Dice giảm theo vòng trong E2

H1 ở đây kiểm tra xem Dice trung bình trên hai miền đích có giảm ít nhất 2 điểm từ mức cao nhất trong chuỗi đến vòng cuối hay không, đồng thời khoảng tin cậy 95% không chứa 0.

| Chỉ số E2 (10 seed, 15 vòng) | Kết quả |
|---|---:|
| Dice trung bình tại vòng đỉnh | 90,20 điểm |
| Dice trung bình ở vòng 15 | 78,49 điểm |
| Mức giảm đỉnh → vòng 15, trung bình ± SD giữa seed | **11,70 ± 7,79 điểm** |
| KTC 95% của mức giảm | **[6,13; 17,27] điểm** |
| Phân tích kiểm tra: vòng 1 → vòng 15 | 11,66 điểm; KTC 95% [6,08; 17,25] |
| Số vòng hoàn thành | 150/150 |

Vì mức giảm trung bình lớn hơn 2 điểm và cận dưới KTC 95% là 6,13 điểm (lớn hơn 0), **H1 được ủng hộ đối với chuỗi E2 trong cấu hình đã thử**. Phân tích vòng 1 đến vòng 15 cho kết quả gần như tương tự, nên kết luận không phụ thuộc đáng kể vào cách chọn vòng đỉnh.

Mức giảm giữa các seed không đồng đều: seed 2, 4 và 8 giảm khoảng 21–24 điểm, trong khi một số seed giảm khoảng 4–5 điểm. Do đó, cần báo cáo cả biến thiên giữa seed, không chỉ báo cáo một con số trung bình.

| Seed | Vòng đạt đỉnh | Dice đỉnh | Dice V15 | Mức giảm (điểm) |
|---:|---:|---:|---:|---:|
| 0 | 1 | 90,96 | 86,89 | 4,07 |
| 1 | 2 | 90,34 | 85,14 | 5,20 |
| 2 | 1 | 89,75 | 66,06 | 23,69 |
| 3 | 2 | 89,91 | 80,52 | 9,40 |
| 4 | 1 | 88,86 | 67,65 | 21,21 |
| 5 | 1 | 90,79 | 76,68 | 14,11 |
| 6 | 1 | 89,91 | 84,80 | 5,11 |
| 7 | 1 | 90,12 | 81,28 | 8,84 |
| 8 | 1 | 90,66 | 69,41 | 21,26 |
| 9 | 2 | 90,68 | 86,52 | 4,15 |

**Giới hạn cần nêu rõ:** kết quả trên chỉ cho thấy Dice giảm khi tiếp tục chuỗi E2. Vì E1 chưa chạy đủ 15 vòng với cùng seed, chưa thể tách phần giảm do TT-SFUDA lặp nhiều lần khỏi phần giảm do tổng hợp FedAvg. KTC ở đây phản ánh khác biệt giữa 10 seed, không phải bất định lấy mẫu bệnh nhân; tập kiểm thử nhỏ gồm 50 ảnh JSRT và 28 ảnh Montgomery.

### 4.5. H2 và H3

| Giả thuyết | Tiêu chí chính | Kết quả hiện có | Kết luận |
|---|---|---|---|
| H2 — ρ nhận diện client làm giảm kết quả toàn cục | Tương quan Spearman ≤ −0,5 và độ chính xác quyết định ≥ 0,8 | Với ảnh hưởng leave-one-out `I_k`: Spearman = −0,31 (mọi vòng), −0,33 (từ vòng 2); độ chính xác lần lượt 0,57 và 0,55 | **Chưa đạt** theo định nghĩa H2 trong đề cương |
| H3 — E5 tốt hơn E2 và E4 | E5 cao hơn mỗi cấu hình ít nhất 2 điểm và G ≥ 0,7 | E5−E2 = +0,3 điểm; E5−E4 = −2,8 điểm; G(E5)=0,57 | **Chưa đạt** |

Phân tích khám phá cho thấy ρ có thể liên hệ với việc một cập nhật cục bộ làm Dice trên chính client tăng hay giảm (AUC 0,76 từ vòng 2), nhưng khả năng dự đoán ảnh hưởng lên mô hình toàn cục yếu hơn (AUC 0,57). Hai câu hỏi này không giống nhau: một cập nhật có thể có lợi tại bệnh viện gửi nó nhưng không có lợi sau khi gộp vào mô hình toàn cục. Vì vậy, kết quả khám phá không được dùng để thay đổi định nghĩa H2.

## 5. Đối chiếu với kế hoạch và tình trạng các hạng mục

| Hạng mục | Trạng thái tại 01/12/2026 | Ghi chú |
|---|---|---|
| Dữ liệu, mô hình nguồn E0 và mốc E6 | Hoàn thành | E6 hiện có 1 seed |
| Hạ tầng chạy hai client và cố định seed | Hoàn thành cho các thí nghiệm được báo cáo | Không dùng các pilot cũ không cố định seed làm bằng chứng chính |
| E1/E2/E4/E5 v2, 5 seed × 5 vòng | Hoàn thành | Bộ so sánh chính hiện tại |
| E2 kiểm tra H1, 10 seed × 15 vòng | Hoàn thành | 150/150 vòng |
| Kiểm thử công thức top2/trọng số | Hoàn thành | 14 kiểm thử đơn vị |
| E5 v3 | Đang tạm dừng | Seed 0 mới đến vòng 3/5; seed 1–4 chưa chạy |
| E3 FedProx trên cấu hình hai client | Chưa hoàn thành | Mới có pilot cũ với 3 client, dừng ở vòng 2; chưa dùng làm kết luận chính |
| E1 đối chứng 15 vòng ghép cặp với E2 | Chưa chạy | Là việc cần ưu tiên để tách nguyên nhân suy giảm |
| Mở rộng seed cho E6 | Chưa thực hiện | Cần nếu tiếp tục dùng G để so sánh chính thức |

## 6. Khó khăn, giới hạn và rủi ro

| Vấn đề | Ảnh hưởng | Hướng xử lý |
|---|---|---|
| E1 chưa có đối chứng 15 vòng cùng seed với E2 | Chưa thể quy suy giảm cho FedAvg hay cho thích nghi lặp | Chạy E1 15 vòng, ưu tiên cùng các seed 0–9 |
| H2 và H3 chưa đạt ngưỡng đề cương | Cơ chế đề xuất chưa được xác nhận như kỳ vọng | Báo cáo trung thực kết quả âm; trao đổi GVHD trước khi thay đổi thiết kế |
| E5 v3 và E3 chưa hoàn thành | Chưa đủ bằng chứng để so sánh các phương pháp mở rộng | Hoàn tất sau khi thống nhất thứ tự ưu tiên và ngân sách GPU |
| GPU RTX 3050 Ti 4 GB | Mỗi vòng hai client mất khoảng 28–30 phút; chạy nhiều seed tốn thời gian | Chạy tuần tự, lưu checkpoint; ưu tiên thí nghiệm có khả năng tách giả thuyết |
| Tập kiểm thử nhỏ và E6 chỉ có 1 seed | Độ khái quát của ước lượng còn hạn chế | Nêu rõ giới hạn; không diễn giải KTC giữa seed như KTC trên bệnh nhân |

## 7. Kế hoạch kỳ tiếp theo

1. Chạy E1 local 15 vòng trên cùng seed với E2 để kiểm tra liệu thích nghi cục bộ cũng giảm tương tự hay không.
2. So sánh kết quả từng client trước thích nghi, sau thích nghi cục bộ và sau tổng hợp để tìm giai đoạn xảy ra suy giảm.
3. Hoàn tất E3 FedProx trên cấu hình hai client; ghi rõ cấu hình và seed để có thể so sánh với E2.
4. Tiếp tục E5 v3 theo thiết kế đã định trước nếu còn đủ thời gian GPU; không chọn ngưỡng dựa trên Dice test.
5. Trao đổi GVHD về cách báo cáo H2/H3 chưa đạt và việc có cần mở rộng số seed của E6 hay không.

## 8. Đề xuất và nội dung xin ý kiến GVHD

Em kính xin thầy góp ý về:

- Thứ tự ưu tiên giữa E1 đối chứng 15 vòng, E3 FedProx và việc tiếp tục E5 v3 trong giới hạn GPU hiện có.
- Cách trình bày H1: kết luận là có suy giảm trong chuỗi E2, nhưng chưa kết luận FedAvg là nguyên nhân.
- Hướng xử lý H2/H3 chưa đạt: tiếp tục kiểm định thiết kế hiện tại hay giữ kết quả âm và xem các proxy khác là nghiên cứu khám phá.

## 9. Giải thích thuật ngữ

| Thuật ngữ | Giải thích ngắn |
|---|---|
| Dice | Điểm đo mức trùng khớp giữa vùng phổi mô hình dự đoán và nhãn tham chiếu; điểm cao hơn thường tốt hơn |
| Client | Bệnh viện hoặc miền dữ liệu tham gia học liên kết; ở đây là JSRT và Montgomery |
| Seed | Giá trị khởi tạo tính ngẫu nhiên; chạy nhiều seed giúp xem kết quả có ổn định không |
| Vòng (round) | Một lượt client thích nghi rồi máy chủ tổng hợp các cập nhật |
| KTC 95% | Khoảng ước lượng mức bất định; nếu khoảng của chênh lệch chứa 0 thì chưa có bằng chứng rõ về khác biệt |
| FedAvg | Cách máy chủ lấy trung bình có trọng số các mô hình/cập nhật từ client |
| Quên miền nguồn | Hiệu năng trên dữ liệu nguồn (Shenzhen) giảm sau khi mô hình thích nghi với các miền đích |
| Local / cục bộ | Mỗi client tự thích nghi, không gửi cập nhật để tổng hợp thành mô hình chung |

## Tài liệu tham khảo đã rà soát

- McMahan, B. và cộng sự (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data*. AISTATS, PMLR 54.
- VS, V., Valanarasu, J. M. J. và Patel, V. M. (2024). *Target and task specific source-free domain adaptive image segmentation*. MIDL, PMLR 250.
- Wang, D. và cộng sự (2021). *Tent: Fully Test-Time Adaptation by Entropy Minimization*. ICLR.
- Niu, S. và cộng sự (2023). *Towards Stable Test-Time Adaptation in Dynamic Wild World*. ICLR.
