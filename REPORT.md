# Báo cáo Day 16 · Buổi 1 Track 4 (bản nháp)

**Mã số:** 2A202604088  
**Seed:** 1597405361 (`seed_offset = 0`)

> Bản này đã điền các số liệu đọc từ `runs.csv` và `submission/config.json`. Hãy tự hoàn thiện các mục đánh dấu **Bạn điền** trước khi xem đây là báo cáo cuối, vì phần giải thích và bảo vệ miệng cần phản ánh suy nghĩ của bạn.

## 0. Kết quả

Validation accuracy của cấu hình nộp: **91.86%**. `runs.csv` hiện có 113 lượt; lượt `final` ghi dự đoán 92% và validation 91.86%.

## 1. Vì sao lượt khởi điểm A học kém?

A đạt 46.41% validation accuracy sau 10 epoch; B đạt 88.32% sau khi bật chuẩn hoá, các thiết lập khác trong hai dòng log không đổi. Đây là so sánh quan sát được từ log.

**Bạn điền:** Dựa trên hình và kiểm tra trong notebook, giải thích điều gì có thể khiến A học kém. Ghi số liệu loss bước 0, kiểm tra overfit 16 ảnh và thống kê đầu vào; nói rõ mỗi kiểm tra giúp loại trừ điều gì.

## 2. Bảng thí nghiệm

| Mã | Lượt tham chiếu | Thay đổi | Dự đoán (%) | Val thực (%) | Hiện tượng / giải thích của tôi |
|---|---|---|---:|---:|---|
| A | Khởi điểm | — | 46.0 | 46.41 | **Bạn điền:** đọc hình và giải thích. |
| B | A | Bật chuẩn hoá | 65.0 | 88.32 | **Bạn điền:** vì sao dự đoán khác kết quả và bạn rút ra gì. |
| C | B | Momentum 0.9 | 90.0 | 90.78 | **Bạn điền:** đọc đường cong / hình tương ứng. |
| G | F | Hidden units 64 | 92.0 | 91.21 | **Bạn điền:** nhận xét thay đổi kiến trúc. |
| H | G | Tăng epochs lên 30 | 92.0 | 91.32 | **Bạn điền:** nhận xét diễn biến qua epoch. |
| I | H | Dropout 0.5 | 92.0 | 91.86 | **Bạn điền:** giải thích dấu hiệu tổng quát hoá theo các hình. |
| final | I | Chạy lại cấu hình đã chọn | 92.0 | 91.86 | Cấu hình lưu trong `submission/config.json`; kiểm tra khả năng tái lập và giải thích lựa chọn. |

## 2b. Ba hình chọn để trình bày

**Bạn điền:** ghi tên/mã lượt và mỗi hình một câu: bạn thấy gì, vì sao, và bạn sẽ đổi gì để xử lý.

1. …
2. …
3. …

## 3. Cấu hình cuối

`hidden=[128]`, ReLU, SGD, learning rate 0.01, momentum 0.9, weight decay 0, batch size 128, 10 epochs, dropout 0.5, normalize bật; scheduler, input noise và label smoothing tắt. Validation accuracy ghi trong cấu hình là 91.86%.

**Bạn điền:** vì sao chọn cấu hình này; nêu ba lượt tốt nhất và ba lượt thấp nhất theo tiêu chí bạn chọn.

## 4. Điều tôi không chắc

**Bạn điền:** ví dụ nhiễu theo seed, giới hạn của validation, hoặc cấu hình chưa thử; hãy ghi điều đúng với trải nghiệm của bạn.

## 5. Nếu có thêm 30 phút

**Bạn điền:** chọn một thử nghiệm, nêu dự đoán trước và lý do.
