#!/usr/bin/env python3
"""Kiểm tra môi trường trước buổi học: Python, thư viện, dữ liệu và một lần huấn luyện thử.

    python check_setup.py

In OK cho từng mục; mục nào THIẾU thì làm theo gợi ý kèm theo.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def kiem(ten: str, ok: bool, goi_y: str = "") -> bool:
    """In một dòng kết quả kiểm tra.

    Args:
        ten: tên mục kiểm.
        ok: kết quả.
        goi_y: câu gợi ý nếu thiếu.

    Returns:
        Chính ``ok``.
    """
    print(f"  [{'OK' if ok else 'THIẾU'}] {ten}" + ("" if ok else f"  → {goi_y}"))
    return ok


THU_VIEN = [("numpy", "numpy"), ("torch", "torch"), ("skimage", "scikit-image"), ("matplotlib", "matplotlib"),
            ("pandas", "pandas"), ("pyarrow", "pyarrow"), ("PIL", "pillow"), ("jupyterlab", "jupyterlab")]


def co_thu_vien(mod: str) -> bool:
    """True nếu nhập được thư viện ``mod``."""
    try:
        importlib.import_module(mod)
    except ImportError:
        return False
    return True


def main() -> None:
    """Chạy các kiểm tra và thoát với mã 1 nếu có mục thiếu."""
    print("Kiểm tra môi trường Day 16 · Buổi 1 Track 4")
    tot = kiem(f"Python {sys.version_info.major}.{sys.version_info.minor} (cần 3.10+)", sys.version_info >= (3, 10),
               "cài Python 3.10 trở lên")
    for mod, pip in THU_VIEN:
        tot &= kiem(f"thư viện {mod}", co_thu_vien(mod), f"pip install {pip}   (hoặc: pip install -r requirements.txt)")
    if not tot:
        sys.exit("Còn thiếu: cài xong rồi chạy lại.")
    import torch
    from torch.torch_version import TorchVersion

    if not kiem(f"PyTorch {torch.__version__} (cần 2.6 trở lên)",
                TorchVersion(str(torch.__version__)) >= "2.6.0",
                "chạy: python -m pip install -r requirements.txt"):
        sys.exit(1)
    print(f"  torch {torch.__version__}, {torch.get_num_threads()} luồng CPU")
    data_ok = (ROOT / "data" / "features.npz").exists() and (ROOT / "data" / "images.npz").exists()
    if not kiem("dữ liệu (data/features.npz, data/images.npz)", data_ok, "chạy: python scripts/prepare_data.py"):
        sys.exit(1)
    import labkit as L
    data = L.load_data(verbose=False)
    L.set_log(None)
    L.set_student("CHECK", "CHECK")
    r = L.run({**L.CONFIG_A, "normalize": True, "momentum": 0.9, "epochs": 3}, "check", data=data, quiet=True)
    reason = "lượt chạy đã phân kỳ" if r.diverged else "val cần vượt 50%"
    if not kiem(f"huấn luyện thử 3 epoch: val {r.val_acc:.1f}% trong {r.seconds:.0f} giây",
                not r.diverged and r.val_acc > 50,
                f"{reason}. Chạy lại python scripts/prepare_data.py rồi kiểm tra lại."):
        sys.exit(1)
    print("Sẵn sàng. Mở: jupyter lab starter.ipynb")


if __name__ == "__main__":
    main()
