# Dữ liệu: GTSRB, từ ảnh đến 1812 con số

Repo này **không chứa dữ liệu**. Bạn tự tải một lần, **trước buổi học**, bằng một lệnh:

```bash
python scripts/prepare_data.py
```

Lệnh tải khoảng 224 MB ảnh train, resize về 32×32, chia train/val, tính đặc trưng, rồi ghi `data/images.npz` và `data/features.npz` (tổng cỡ vài chục MB). Mất vài phút, chủ yếu do tải. Xong thì chạy `python check_setup.py`.

## Nguồn và trích dẫn

| | |
|---|---|
| Bộ dữ liệu | **GTSRB**, German Traffic Sign Recognition Benchmark: 43 loại biển báo giao thông Đức, ảnh thật nhiều điều kiện sáng, kích thước thay đổi |
| Bản dùng trong lab | Hugging Face [`tanganke/gtsrb`](https://huggingface.co/datasets/tanganke/gtsrb), split `train` (26 640 ảnh), định dạng parquet |
| Địa chỉ tải | `https://huggingface.co/api/datasets/tanganke/gtsrb/parquet/default/train/0.parquet` (script dùng đúng địa chỉ này) |
| Nơi phát hành gốc | trang benchmark do Ruhr-Universität Bochum, nay được duy trì tại [GermanTrafficSignBenchmarks](https://github.com/houbensebastian/GermanTrafficSignBenchmarks); gói tải gốc: [sid.erda.dk](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html) |

**Hãy trích dẫn khi dùng hoặc nhắc tới bộ dữ liệu:**

```bibtex
@inproceedings{Stallkamp-IJCNN-2011,
  author    = {Johannes Stallkamp and Marc Schlipsing and Jan Salmen and Christian Igel},
  title     = {The {G}erman {T}raffic {S}ign {R}ecognition {B}enchmark: A multi-class classification competition},
  booktitle = {IEEE International Joint Conference on Neural Networks},
  pages     = {1453--1460},
  year      = {2011}
}
@article{Stallkamp2012,
  author  = {Johannes Stallkamp and Marc Schlipsing and Jan Salmen and Christian Igel},
  title   = {Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition},
  journal = {Neural Networks},
  year    = {2012},
  doi     = {10.1016/j.neunet.2012.02.016}
}
```

> [!NOTE]
> **Giấy phép: chưa xác nhận.** Bản Hugging Face không ghi giấy phép; trang phát hành gốc cũng không nêu điều khoản sử dụng hay phân phối lại (kiểm tra ngày 27/11/2026). Vì vậy repo này không phân phối ảnh nào; mỗi người tải từ nguồn về máy mình để học tập trong khuôn khổ khoá học. Đừng đăng lại dữ liệu lên nơi công khai. Muốn dùng ngoài lớp, hãy hỏi người duy trì benchmark.

## Từng bước: ảnh → đặc trưng → train/val

`scripts/prepare_data.py` làm năm bước. Mỗi bước là một hàm, bạn có thể tự chạy để hiểu:

| # | Hàm | Việc làm | Kết quả |
|---|---|---|---|
| 1 | `download_train` | tải parquet vào `data/raw/train.parquet` | file ~224 MB |
| 2 | `to_images` | giải mã ảnh, resize 32×32 RGB (bilinear) | `X` uint8 (26 640, 32, 32, 3), nhãn `y` (26 640,) |
| 3 | `labkit.data.split_train_val` | chia val theo **khối 30 ảnh**, phân tầng theo lớp | mảng bool `is_val`: **train 22 770 / val 3 870** |
| 4 | `labkit.features.extract_features` | HOG + lưới màu | (N, **1812**) mỗi ảnh |
| 5 | `check_manifest` | đối chiếu `MANIFEST.json` | in "Khớp MANIFEST" nếu giống coach |

### Vì sao chia val theo khối 30 ảnh?

Ảnh train của GTSRB đi theo *track*: 30 ảnh liên tiếp là **cùng một biển** chụp ở các khoảng cách khác nhau. Nếu chia từng ảnh ngẫu nhiên, ảnh của cùng một biển nằm ở cả train lẫn val, mô hình "thấy trước đáp án" và val cao giả tạo. Nên cả khối 30 ảnh đi cùng một phía, và mỗi lớp góp khoảng 1/8 số khối làm val, nên val có đủ **43/43 lớp** (mỗi lớp ≥ 30 ảnh). Hạt giống cố định (2026) nên mọi người có cùng train/val. Bạn **không tự chia** dữ liệu trong lab.

### Từ ảnh 32×32 đến 1812 số

MLP chỉ nhận một dãy số. Ảnh biển báo được tóm tắt thành hai phần:

- **HOG** (Histogram of Oriented Gradients): ảnh xám → gradient mỗi điểm (độ sáng đổi nhanh cỡ nào, theo hướng nào; chỗ có **cạnh** thì lớn) → lưới **8×8 ô** (mỗi ô 4×4 điểm ảnh), mỗi ô gom gradient vào **9 hướng** → chuẩn hoá theo khối **2×2 ô** trượt từng ô (7×7 = 49 khối × 36 số) = **1764** số.
- **Lưới màu**: lưới 4×4 vùng (mỗi vùng 8×8 điểm ảnh), trung bình R, G, B mỗi vùng = 4×4×3 = **48** số.

Tổng **1764 + 48 = 1812**. Tự thử trong notebook: `L.show_hog(data.img_tr[0])`.

### Tự chạy rời từng bước (tuỳ chọn)

```python
import numpy as np
from scripts.prepare_data import download_train, to_images
from labkit.data import split_train_val
from labkit.features import extract_features

pq = download_train(__import__("pathlib").Path("data/raw"))   # 1
X, y = to_images(pq)                                           # 2
is_val = split_train_val(y)                                    # 3: train 22 770 / val 3 870
F_val = extract_features(X[is_val][:100])                      # 4: (100, 1812)
print(F_val.shape)
```

## Nếu `prepare_data.py` báo "KHÁC manifest"

Nguồn dữ liệu có thể đã đổi so với bản coach dùng. Đừng huấn luyện tiếp: báo coach.
