"""Đóng gói bài nộp: lưu trọng số tốt nhất và sinh file dự đoán trên tập test không nhãn."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .features import extract_features
from .model import CHECKPOINT_FORMAT_VERSION, load_model, predict_array
from .train import Run, current_data, current_student

VAL_GATE = 90.0                      # chỉ nộp khi accuracy val > 90%
SUBMISSION_DIR = Path("submission")


def save_submission(r: Run, out: str | Path = SUBMISSION_DIR) -> Path:
    """Lưu trọng số tốt nhất vào ``submission/model.pt`` và ``submission/config.json``.

    Args:
        r: ``Run`` huấn luyện lại cấu hình tốt nhất từ đầu với ``seed_offset = 0``.
        out: thư mục ghi bài nộp.

    Returns:
        Đường dẫn ``model.pt``.

    Raises:
        RuntimeError: nếu chưa ``set_student``.
        ValueError: nếu ``seed_offset`` khác 0 hoặc accuracy val (tính lại từ mạng) chưa vượt 90%.

    Example:
        >>> rFinal = run(BEST, "final")
        >>> save_submission(rFinal)
        Đã lưu submission/model.pt (val 91.68%).
    """
    cur = current_student()
    if r.seed_offset != 0:
        raise ValueError("Bản nộp phải huấn luyện với seed_offset=0 (seed theo mã số + mã phiên) để coach tái lập.")
    data = current_data()
    val = float((predict_array(r.net, r.mean, r.std, data.Fval) == data.yval).mean()) * 100
    if not val > VAL_GATE:
        raise ValueError(f"Accuracy val = {val:.2f}% chưa vượt {VAL_GATE:.0f}%. Tiếp tục tinh chỉnh rồi nộp sau.")
    out = Path(out)
    out.mkdir(exist_ok=True)
    cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.config.items()}
    meta = dict(student_id=cur["student_id"], session_tag=cur["session_tag"], seed=r.seed, seed_offset=r.seed_offset,
                init_hash=r.init_hash, val_acc=round(val, 2), config=cfg, in_dim=int(data.Ftr.shape[1]),
                n_classes=int(r.net[-1].out_features), torch=str(torch.__version__), labkit=__version__, tag=r.tag)
    mean = None if r.mean is None else torch.from_numpy(r.mean)
    std = None if r.std is None else torch.from_numpy(r.std)
    torch.save(dict(format_version=CHECKPOINT_FORMAT_VERSION, state_dict=r.net.state_dict(),
                    mean=mean, std=std, meta=meta), out / "model.pt")
    (out / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu {out / 'model.pt'} (val {val:.2f}%). Tiếp: make_predictions() khi coach phát tập test.")
    return out / "model.pt"


def make_predictions(test_images: str | Path = "test_images.npz", sub: str | Path = SUBMISSION_DIR) -> Path:
    """Sinh ``submission/predictions.csv`` (cột ``index,label``) trên tập test KHÔNG nhãn mà coach phát.

    Args:
        test_images: đường dẫn ``test_images.npz`` (khoá ``X_test``, ảnh uint8 hình (N, 32, 32, 3)).
        sub: thư mục bài nộp chứa ``model.pt``.

    Returns:
        Đường dẫn ``predictions.csv``.

    Raises:
        FileNotFoundError: nếu chưa có ``model.pt`` (chạy ``save_submission`` trước) hoặc ``test_images.npz``.

    Example:
        >>> make_predictions("test_images.npz")
        Đã ghi submission/predictions.csv (12630 dự đoán)
    """
    sub = Path(sub)
    net, mean, std, _ = load_model(sub / "model.pt")
    x = np.load(test_images)["X_test"]
    pred = predict_array(net, mean, std, extract_features(x))
    p = sub / "predictions.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "label"])
        w.writerows(enumerate(pred.tolist()))
    print(f"Đã ghi {p} ({len(pred)} dự đoán)")
    return p
