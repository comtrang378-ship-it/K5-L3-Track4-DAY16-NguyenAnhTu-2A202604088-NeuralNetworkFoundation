# Nộp bài Day 16 · Buổi 1 Track 4

Mỗi học viên nộp repo của mình trên GitHub. Xem [rubric](Rubric.md) để biết điều kiện chấm.

## Tên repo

Dùng mẫu `K5-L3-Track4-DAY16-HoVaTen-MSSV-NeuralNetworkFoundation`.

Thay `HoVaTen` và `MSSV` bằng thông tin của bạn. Viết họ tên không dấu, không khoảng trắng. Mẫu dùng quy ước nộp cá nhân của AI20K và thêm `Track4` để nhận diện track.

Ví dụ `K5-L3-Track4-DAY16-NguyenVanAn-20241234-NeuralNetworkFoundation`. Xem [quy định chung AI20K](https://docs.google.com/document/d/1B8_fm3z2rF3puF3ehDucY5ZThoDqWEu2QV7tPaaq13g/edit).

## Tạo repo cá nhân và trỏ `origin` về đó

Bạn clone repo Student của lớp, nên `origin` ban đầu trỏ về `VinUni-AI20k/...-Student`. **Không đẩy bài lên repo đó.** Làm một lần trước khi nộp:

1. Tạo repo trống trên tài khoản GitHub của bạn với tên theo mẫu trên (không chọn thêm README, `.gitignore` hay license).
2. Đổi `origin` sang repo mới và kiểm lại:

   ```bash
   git remote rename origin upstream
   git remote add origin https://github.com/<tai-khoan-cua-ban>/K5-L3-Track4-DAY16-HoVaTen-MSSV-NeuralNetworkFoundation.git
   git remote -v
   ```

   Nếu đã cài và đăng nhập [GitHub CLI](https://cli.github.com/), có thể làm gộp hai bước: `git remote rename origin upstream` rồi `gh repo create K5-L3-Track4-DAY16-HoVaTen-MSSV-NeuralNetworkFoundation --private --source . --remote origin`.

`upstream` vẫn giữ repo của lớp để bạn `git pull upstream main` khi coach cập nhật labkit.

## Tệp cần nộp

| Tệp | Cách chuẩn bị |
|---|---|
| `starter.ipynb` | Chạy các ô đã làm, lưu notebook cùng output. |
| `runs.csv` | Dùng file labkit ghi tự động. Dòng `final` phải có dự đoán. |
| `submission/model.pt` | Chạy lại cấu hình đã chọn với `seed_offset=0` và lưu bằng `L.save_submission()` khi val vượt 90%. |
| `submission/config.json` | Lấy từ cùng lần gọi `L.save_submission()`. |
| `submission/predictions.csv` | Đặt `test_images.npz` do coach phát ở thư mục repo, rồi chạy `L.make_predictions("test_images.npz")`. |
| `REPORT.md` | Sao chép [mẫu báo cáo](REPORT_TEMPLATE.md), điền kết quả và lưu ở gốc repo. |

Dùng PyTorch **2.6 trở lên**. Nếu đã tạo `model.pt` bằng starter cũ, xuất lại checkpoint bằng labkit mới rồi tạo lại `predictions.csv`.

## Kiểm tra, đẩy và gửi link

1. Kiểm tra `git remote -v`: `origin` phải là repo cá nhân của bạn, không phải `VinUni-AI20k/...-Student` (xem mục trên). Mở notebook để xác nhận output đã lưu, mở `runs.csv` để kiểm tra dòng `final` và xác nhận `predictions.csv` có cột `index,label`.
2. Từ gốc repo, stage và đẩy đúng sáu tệp sau. Giữ `test_images.npz` và dữ liệu GTSRB ở máy của bạn.

   ```bash
   git add -- starter.ipynb runs.csv submission/model.pt submission/config.json submission/predictions.csv REPORT.md
   git diff --cached --name-only
   git commit -m "Nộp lab Day 16"
   git push -u origin HEAD
   ```

3. Mở repo trên GitHub để kiểm đủ tệp đã lên. Gửi URL repo vào kênh nhận bài Day 16 do Key Coach thông báo cho lớp. Nếu repo riêng tư, làm theo hướng dẫn cấp quyền xem bài của lớp.

## Hạn nộp

Hạn mặc định là **23:59 ngày làm lab, giờ Việt Nam (ICT, UTC+7)**. Nếu Key Coach thông báo hạn riêng, dùng mốc của lớp.
