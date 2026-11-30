"""Mô hình MLP và các hàm suy luận/đọc-ghi trọng số của bộ kit."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.torch_version import TorchVersion

from .data import N_CLASSES

ACTIVATIONS: dict[str, type[torch.nn.Module]] = {
    "relu": torch.nn.ReLU, "tanh": torch.nn.Tanh, "sigmoid": torch.nn.Sigmoid,
}
MAX_PARAMS = 2_000_000
CHECKPOINT_FORMAT_VERSION = 2


def build_net(in_dim: int, hidden: tuple[int, ...], dropout: float = 0.0, activation: str = "relu",
              n_classes: int = N_CLASSES) -> torch.nn.Sequential:
    """Dựng MLP: Linear → hàm kích hoạt (→ Dropout) lặp theo ``hidden``, rồi Linear ra ``n_classes`` logit.

    Args:
        in_dim: số đặc trưng đầu vào (1812).
        hidden: số nơ-ron của từng lớp ẩn, ví dụ ``(512, 256)``.
        dropout: xác suất tắt nơ-ron sau mỗi lớp ẩn; 0 là không dùng.
        activation: ``"relu"``, ``"tanh"`` hoặc ``"sigmoid"``.
        n_classes: số lớp đầu ra.

    Returns:
        ``torch.nn.Sequential`` chưa huấn luyện.

    Raises:
        ValueError: nếu ``activation`` không được hỗ trợ.

    Example:
        >>> net = build_net(1812, (128,), dropout=0.2, activation="relu")
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation phải thuộc {sorted(ACTIVATIONS)}")
    layers: list[torch.nn.Module] = []
    i = in_dim
    for h in hidden:
        layers += [torch.nn.Linear(i, h), ACTIVATIONS[activation]()]
        if dropout:
            layers.append(torch.nn.Dropout(dropout))
        i = h
    layers.append(torch.nn.Linear(i, n_classes))
    return torch.nn.Sequential(*layers)


def linear_layers(net: torch.nn.Sequential) -> list[torch.nn.Linear]:
    """Danh sách các lớp Linear của mạng theo thứ tự từ đầu vào đến đầu ra.

    Args:
        net: mạng do ``build_net`` dựng.

    Returns:
        Các lớp ``torch.nn.Linear``.
    """
    return [m for m in net if isinstance(m, torch.nn.Linear)]


def init_fingerprint(net: torch.nn.Module) -> str:
    """Dấu vân tay của trọng số khởi tạo (băm lớp Linear đầu).

    Cùng seed và cùng kiến trúc cho cùng dấu vân tay; coach dùng nó để kiểm bài nộp có đúng seed hay không.

    Args:
        net: mạng vừa dựng, chưa huấn luyện.

    Returns:
        Chuỗi 16 ký tự hex.
    """
    w = next(net.parameters()).detach().numpy().astype(np.float32)
    return hashlib.sha256(w.tobytes()).hexdigest()[:16]


def _standardize(f: np.ndarray, mean: np.ndarray | None, std: np.ndarray | None) -> np.ndarray:
    return f if mean is None else (f - mean) / std


def predict_proba(net: torch.nn.Module, mean: np.ndarray | None, std: np.ndarray | None,
                  f: np.ndarray) -> np.ndarray:
    """Xác suất softmax cho từng lớp.

    Args:
        net: mạng đã huấn luyện.
        mean: trung bình dùng để chuẩn hoá (None nếu không chuẩn hoá).
        std: độ lệch chuẩn dùng để chuẩn hoá (None nếu không chuẩn hoá).
        f: đặc trưng thô hình (N, 1812).

    Returns:
        Mảng float32 hình (N, 43).
    """
    net.eval()
    with torch.no_grad():
        p = torch.softmax(net(torch.tensor(_standardize(f, mean, std))), dim=1)
    return torch.nan_to_num(p).numpy()


def predict_array(net: torch.nn.Module, mean: np.ndarray | None, std: np.ndarray | None,
                  f: np.ndarray) -> np.ndarray:
    """Lớp dự đoán (argmax) cho ma trận đặc trưng ``f``.

    Args:
        net: mạng đã huấn luyện.
        mean: trung bình chuẩn hoá hoặc None.
        std: độ lệch chuẩn chuẩn hoá hoặc None.
        f: đặc trưng thô hình (N, 1812).

    Returns:
        Mảng int hình (N,).
    """
    return predict_proba(net, mean, std, f).argmax(1)


def load_model(path: str | Path) -> tuple[torch.nn.Sequential, np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Nạp ``model.pt`` do ``save_submission`` ghi.

    Args:
        path: đường dẫn tới ``model.pt``.

    Returns:
        Bộ bốn (mạng ở chế độ eval, mean, std, meta). ``meta`` chứa mã số, seed, cấu hình...

    Raises:
        FileNotFoundError: nếu file không tồn tại.
        ValueError: nếu kiến trúc hoặc dữ liệu chuẩn hoá không hợp lệ.
        RuntimeError: nếu PyTorch cũ hơn 2.6 hoặc checkpoint không nạp được.
    """
    if TorchVersion(str(torch.__version__)) < "2.6.0":
        raise RuntimeError("Cần PyTorch 2.6 trở lên để nạp model.pt.")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Định dạng checkpoint đã cũ. Xuất lại model.pt bằng labkit mới.")
    m = ck["meta"]
    cfg = m["config"]
    sizes = (m["in_dim"], *cfg["hidden"], m["n_classes"])
    if any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Kích thước các lớp phải là số nguyên dương.")
    if sum((inputs + 1) * outputs for inputs, outputs in zip(sizes, sizes[1:])) > MAX_PARAMS:
        raise ValueError("Mô hình vượt giới hạn 2 triệu tham số.")
    mean, std = ck["mean"], ck["std"]
    if mean is not None or std is not None:
        if any(not isinstance(v, torch.Tensor) or v.shape != (sizes[0],)
               or v.dtype != torch.float32 or not torch.isfinite(v).all() for v in (mean, std)):
            raise ValueError("mean/std phải là hai tensor float32 hữu hạn, khớp số đặc trưng.")
        if not (std > 0).all():
            raise ValueError("std phải dương.")
        mean, std = mean.numpy(), std.numpy()
    net = build_net(sizes[0], tuple(cfg["hidden"]), cfg["dropout"],
                    cfg.get("activation", "relu"), sizes[-1])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, mean, std, m
