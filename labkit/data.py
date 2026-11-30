"""Dữ liệu GTSRB cho lab: tên lớp, cách chia train/val và hàm nạp dữ liệu đã chuẩn bị.

Dữ liệu KHÔNG nằm trong repo. Chạy ``python scripts/prepare_data.py`` (trước buổi học) để tải ảnh
train từ nguồn, chia train/val và tính đặc trưng HOG + màu. Xem ``data/README.md``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
N_CLASSES = 43
BLOCK = 30          # 30 ảnh liên tiếp trong train là cùng một biển (một "track")
SPLIT_SEED = 2026   # cố định để mọi học viên có cùng train/val

CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70", "Speed limit 80",
    "End of speed limit 80", "Speed limit 100", "Speed limit 120", "No passing", "No passing (>3.5 t)",
    "Right-of-way at next intersection", "Priority road", "Yield", "Stop", "No vehicles", "No vehicles >3.5 t",
    "No entry", "General caution", "Dangerous curve left", "Dangerous curve right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows on the right", "Road work", "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing", "End of all speed/passing limits",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left",
    "Keep right", "Keep left", "Roundabout mandatory", "End of no passing", "End of no passing (>3.5 t)",
]


def split_train_val(y_train: np.ndarray) -> np.ndarray:
    """Chia validation theo khối 30 ảnh liền nhau, phân tầng theo lớp.

    Ảnh train của GTSRB đi theo "track": 30 ảnh liên tiếp là cùng một biển chụp ở các khoảng cách khác
    nhau. Chia từng ảnh ngẫu nhiên sẽ đặt ảnh của cùng một biển vào cả train lẫn val, làm val cao giả tạo.
    Vì vậy mỗi lớp lấy ``ceil(số khối / 8)`` khối (tối thiểu 1) làm val, cố định bằng ``SPLIT_SEED``.

    Args:
        y_train: nhãn của toàn bộ ảnh train theo đúng thứ tự gốc, độ dài chia hết cho ``BLOCK``.

    Returns:
        Mảng bool cùng độ dài ``y_train``; True nếu ảnh thuộc tập validation.

    Raises:
        ValueError: nếu độ dài không chia hết cho 30 hoặc một khối chứa nhiều hơn một lớp
            (nghĩa là thứ tự dữ liệu không còn như bản gốc).

    Example:
        >>> is_val = split_train_val(y_train)
        >>> int(is_val.sum()), int((~is_val).sum())
        (3870, 22770)
    """
    n = len(y_train)
    if n % BLOCK:
        raise ValueError(f"Số ảnh train ({n}) phải chia hết cho {BLOCK}.")
    nb = n // BLOCK
    nhan = np.asarray(y_train).reshape(nb, BLOCK)
    if not (nhan == nhan[:, :1]).all():
        raise ValueError("Mỗi khối 30 ảnh phải cùng một lớp: thứ tự dữ liệu train đã bị đổi.")
    nhan = nhan[:, 0]
    rng = np.random.RandomState(SPLIT_SEED)
    chon: list[int] = []
    for c in range(N_CLASSES):
        ds = np.where(nhan == c)[0]
        chon += list(rng.choice(ds, max(1, math.ceil(len(ds) / 8)), replace=False))
    val_khoi = np.zeros(nb, dtype=bool)
    val_khoi[chon] = True
    return np.repeat(val_khoi, BLOCK)


@dataclass
class Dataset:
    """Dữ liệu train/val đã chuẩn bị: đặc trưng, nhãn và ảnh gốc 32×32 (để trực quan hoá).

    Attributes:
        Ftr: đặc trưng train, float32, hình (N_train, 1812).
        ytr: nhãn train, int64, hình (N_train,).
        Fval: đặc trưng val, float32, hình (N_val, 1812).
        yval: nhãn val, int64, hình (N_val,).
        img_tr: ảnh train gốc, uint8, hình (N_train, 32, 32, 3).
        img_val: ảnh val gốc, uint8, hình (N_val, 32, 32, 3).
    """

    Ftr: np.ndarray
    ytr: np.ndarray
    Fval: np.ndarray
    yval: np.ndarray
    img_tr: np.ndarray
    img_val: np.ndarray

    def split(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trả về (đặc trưng, nhãn, ảnh) của một tập.

        Args:
            name: ``"train"`` hoặc ``"val"``.

        Returns:
            Bộ ba (đặc trưng, nhãn, ảnh gốc).

        Raises:
            ValueError: nếu ``name`` không hợp lệ.
        """
        if name == "train":
            return self.Ftr, self.ytr, self.img_tr
        if name == "val":
            return self.Fval, self.yval, self.img_val
        raise ValueError("name phải là 'train' hoặc 'val'.")


def load_data(data_dir: str | Path = DATA_DIR, verbose: bool = True) -> Dataset:
    """Nạp dữ liệu đã chuẩn bị bởi ``scripts/prepare_data.py``.

    Args:
        data_dir: thư mục chứa ``features.npz`` và ``images.npz``.
        verbose: in một dòng tóm tắt nếu True.

    Returns:
        ``Dataset`` gồm đặc trưng, nhãn và ảnh của train và val.

    Raises:
        FileNotFoundError: nếu chưa chạy ``scripts/prepare_data.py``.

    Example:
        >>> data = load_data()
        train 22770 · val 3870 · 1812 đặc trưng
    """
    d = Path(data_dir)
    f, im = d / "features.npz", d / "images.npz"
    if not f.exists() or not im.exists():
        raise FileNotFoundError("Chưa có dữ liệu. Chạy trước: python scripts/prepare_data.py (xem data/README.md).")
    zf, zi = np.load(f), np.load(im)
    ds = Dataset(zf["F_train"], zf["y_train"].astype(np.int64), zf["F_val"], zf["y_val"].astype(np.int64),
                 zi["X_train"], zi["X_val"])
    if verbose:
        print(f"train {len(ds.ytr)} · val {len(ds.yval)} · {ds.Ftr.shape[1]} đặc trưng")
    return ds
