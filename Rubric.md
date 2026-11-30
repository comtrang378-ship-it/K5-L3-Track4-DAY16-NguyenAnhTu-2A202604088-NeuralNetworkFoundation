# Rubric · Day 16 · Buổi 1 Track 4

Điểm gồm **100 điểm cơ bản** và tối đa **+10 điểm cộng** (tổng tối đa 110). Bài chấm cả **kết quả** lẫn **cách bạn làm ra kết quả**: một agent quét lưới tham số cho ra con số đẹp, nhưng không tự lấy được điểm đoán trước, giải thích và bảo vệ miệng.

## Điều kiện để được chấm

> [!IMPORTANT]
> Bài chỉ được chấm khi **nộp được**: accuracy **val > 90%** (`save_submission` tự kiểm), có `model.pt`, `config.json`, `predictions.csv`, `runs.csv`, `REPORT.md` và `starter.ipynb` đã chạy, giữ output. Bài phải **tái lập được** từ mã số + mã phiên và **không** có dấu hiệu dùng chung trọng số với bạn khác. Chưa đạt thì tiếp tục tinh chỉnh rồi nộp khi đạt (trong thời hạn coach đặt). Không nộp được thì phần độ chính xác và điểm cộng là 0.

## Điểm cơ bản (100)

| Tiêu chí | Điểm | Chấm thế nào |
|---|---:|---|
| **Độ chính xác trên test** | 35 | tuyến tính theo accuracy test: **80% → 0**, **90% → 25**, **≥ 93% → 35** |
| **Dự đoán trước và quá trình** | 20 | xem bảng dưới |
| **Chẩn đoán và giải thích** | 20 | đọc `REPORT.md`, xem bảng dưới |
| **Bảo vệ miệng** | 15 | coach đổi một núm, bạn dự đoán tại chỗ và giải thích (không dùng máy) |
| **Repo và tái lập** | 10 | `grade.py --reproduce` khớp; đủ tệp; notebook đã chạy, giữ output |

### Dự đoán trước và quá trình (20)

| Mục | Điểm | Cách đạt |
|---|---:|---|
| Có dự đoán **trước** mỗi lần chạy | 10 | `L.predict(...)` trước mỗi `L.run(...)` được ghi vào `runs.csv`, kể cả `final`. Điểm = 10 × tỉ lệ lượt có dự đoán. |
| Dự đoán sát kết quả | 5 | sai số trung bình giữa dự đoán và val thật: ≤ 3 điểm % → 5; ≤ 6 → 3; ≤ 10 → 1; hơn thế → 0 |
| Thay đổi **một** tham số mỗi thí nghiệm | 5 | Coach đối chiếu cấu hình với lượt tham chiếu đã ghi. Hầu hết thí nghiệm chỉ đổi một tham số → 5, thỉnh thoảng đổi nhiều tham số → 3, thường xuyên → 0. |

Ghi lượt tham chiếu trong lý do của `L.predict` và trong bảng thí nghiệm. Coach đánh giá theo lượt được ghi, có thể là một lượt chạy trước đó. Ở E, đổi optimizer ở cùng learning rate rồi dò learning rate ở lượt riêng nếu cần. Ở F, đổi batch size trước, sau đó giữ batch size khi dò learning rate qua F-lr. Ở K, chỉ đổi `scheduler`. Thử `input_noise` hoặc `label_smoothing` ở lượt L riêng. A là lượt khởi điểm. `final` chạy lại cấu hình đã chọn và được tính điểm dự đoán như các lượt khác.

### Chẩn đoán và giải thích (20)

| Mục | Điểm | Cách đạt |
|---|---:|---|
| Chẩn đoán thí nghiệm A | 8 | nêu **bằng chứng**: loss bước 0, kết quả overfit 16 ảnh, thống kê đầu vào, so sánh trước/sau (B so với A); nói rõ phép kiểm đạt loại trừ điều gì |
| Bảng thí nghiệm và hiện tượng | 7 | mỗi thí nghiệm có dự đoán, kết quả, **hiện tượng** (underfit, overfit, phân kỳ, gradient nổ/biến mất…) và vì sao, dựa trên hình |
| Ba hình trình chiếu và điều không chắc | 5 | chọn đúng hình cho đúng hiện tượng; nêu điều bạn **không chắc** (nhiễu theo seed, giới hạn của val, điều chưa thử) |

## Điểm cộng (tối đa +10)

Điểm cộng theo **accuracy test của bản nộp** (lấy **bậc cao nhất** đạt được) và chỉ tính khi bài hợp lệ:

| Bậc | Accuracy test | Cộng |
|---|---:|---:|
| Challenge | ≥ 91,5% | +3 |
| Boss | ≥ 92,5% | +6 |
| Boss+ | ≥ 93,5% | +8 |
| Thách thức mở | ≥ 95% | +10 |

- Bậc Boss trở lên cần **kỹ thuật ngoài bài giảng** (lịch learning rate, nhiễu đầu vào, label smoothing, mạng sâu hơn…) và bạn phải **giải thích vì sao nó giúp**.
- **Thách thức mở (≥ 95%)**: trong các lần chạy thử của người soạn, MLP trên đặc trưng HOG + màu chưa chạm mức này (tốt nhất khoảng 93%). Ai đạt được: trình bày cách làm.
- **Trình bày nổi bật +2**: coach chọn nhóm có phần trình bày 3 hình rõ nhất (thấy gì, vì sao, đổi gì để sửa). Tổng không vượt 110.

## Ví dụ tính điểm

| Bài | Test | Chính xác | Quá trình | Giải thích | Miệng | Tái lập | Cộng | **Tổng** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Làm cẩn thận, cấu hình cơ bản | 90,2% | 25,7 | 16 | 15 | 11 | 10 | 0 | **77,7** |
| Có dropout, hiểu rõ từng hình | 91,6% | 30,3 | 18 | 17 | 13 | 10 | +3 | **91,3** |
| Cấu hình nâng cao, giải thích được | 93,1% | 35,0 | 19 | 18 | 14 | 10 | +6 | **102,0** |

## Bài bị giữ lại

Cờ nghiêm trọng (dùng chung trọng số, mã phiên hoặc seed không khớp, `predictions.csv` không do `model.pt` sinh ra, không tái lập được…): phần độ chính xác, điểm cộng và tái lập **chưa được tính** cho tới khi coach hỏi miệng và xác nhận. Chép bài bị phát hiện bằng mã phiên, seed, dấu vân tay khởi tạo, so trọng số giữa các bài và huấn luyện lại từ `config.json`.

## Để có điểm tốt

1. Làm theo `example.ipynb`: mỗi lần **đoán trước**, **một thay đổi**, rồi **đọc hình** (`L.viz.report`).
2. Ghi lại lý do ngay lúc chạy; đừng đợi tới lúc viết báo cáo.
3. Chọn 3 hình cho 3 hiện tượng từ chính các lần chạy của bạn.
4. Nói được điều bạn **không** chắc: điểm giải thích thưởng sự trung thực.
