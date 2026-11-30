"""Đặc trưng ảnh: HOG + lưới màu (1812 số cho mỗi ảnh 32×32).

MLP chỉ nhận một dãy số, nên ảnh được tóm tắt thành đặc trưng:

* **HOG** (Histogram of Oriented Gradients): ảnh xám 32×32 → ô 4×4 điểm ảnh (lưới 8×8 ô) → mỗi ô
  gom gradient vào 9 hướng → chuẩn hoá theo khối 2×2 ô trượt từng ô (7×7 khối × 36 số) = 1764 số.
* **Lưới màu**: chia ảnh thành lưới 4×4 vùng 8×8 điểm ảnh, lấy trung bình R, G, B mỗi vùng = 48 số.
"""
from __future__ import annotations

import numpy as np

N_HOG = 7 * 7 * 2 * 2 * 9      # 1764
N_COLOR = 4 * 4 * 3            # 48
N_FEATURES = N_HOG + N_COLOR   # 1812


def extract_features(imgs: np.ndarray) -> np.ndarray:
    """Đổi ảnh 32×32 RGB thành vector 1812 số: HOG (1764) + lưới màu (48).

    Args:
        imgs: mảng uint8 hình (N, 32, 32, 3).

    Returns:
        Mảng float32 hình (N, 1812). Cột 0..1763 là HOG, cột 1764..1811 là lưới màu.

    Raises:
        ValueError: nếu ảnh không phải 32×32×3.

    Example:
        >>> extract_features(images[:5]).shape
        (5, 1812)
    """
    from skimage.feature import hog

    if imgs.ndim != 4 or imgs.shape[1:] != (32, 32, 3):
        raise ValueError(f"Cần ảnh hình (N, 32, 32, 3), nhận {imgs.shape}.")
    gray = imgs.astype(np.float32).mean(-1)
    h = np.stack([hog(g, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), feature_vector=True)
                  for g in gray])
    c = imgs.reshape(len(imgs), 4, 8, 4, 8, 3).astype(np.float32).mean((2, 4)).reshape(len(imgs), -1) / 255
    return np.hstack([h, c]).astype(np.float32)


def show_hog(img: np.ndarray, title: str = "") -> None:
    """Vẽ ảnh gốc, ảnh xám, hình HOG và lưới màu của một ảnh để hiểu đặc trưng nhìn thấy gì.

    Mỗi đoạn thẳng trong hình HOG là hướng cạnh trội của một ô 4×4; đoạn càng sáng cạnh càng mạnh.

    Args:
        img: ảnh uint8 hình (32, 32, 3).
        title: tiêu đề chung của hình.

    Example:
        >>> show_hog(data.img_tr[0], "Stop")
    """
    import matplotlib.pyplot as plt
    from skimage.feature import hog

    gray = img.astype(np.float32).mean(-1)
    _, hog_img = hog(gray, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), visualize=True)
    grid = img.reshape(4, 8, 4, 8, 3).astype(np.float32).mean((1, 3)) / 255
    fig, ax = plt.subplots(1, 4, figsize=(11, 3))
    for a, im, t, kw in [(ax[0], img, "ảnh 32×32", {}), (ax[1], gray, "ảnh xám", {"cmap": "gray"}),
                         (ax[2], hog_img, "HOG: hướng cạnh mỗi ô 4×4", {"cmap": "gray"}),
                         (ax[3], grid, "lưới màu 4×4", {"interpolation": "nearest"})]:
        a.imshow(im, **kw)
        a.set_title(t, fontsize=10)
        a.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()
