#!/usr/bin/env python3
"""Chuẩn bị dữ liệu cho lab: tải ảnh train GTSRB, resize 32×32, chia train/val, tính HOG + màu.

Chạy MỘT LẦN, **trước buổi học** (tải khoảng 224 MB)::

    python scripts/prepare_data.py

Các bước (mỗi bước là một hàm bạn có thể gọi riêng, xem ``data/README.md``):

1. ``download_train``  tải file parquet ảnh train vào ``data/raw/``
2. ``to_images``       giải mã và resize về 32×32 RGB
3. ``split_train_val`` chia validation theo khối 30 ảnh, phân tầng theo lớp (``labkit.data``)
4. ``to_features``     tính đặc trưng HOG + lưới màu = 1812 số mỗi ảnh (``labkit.features``)
5. ``check_manifest``  đối chiếu với ``data/MANIFEST.json`` để chắc split giống coach

Kết quả: ``data/images.npz`` (ảnh) và ``data/features.npz`` (đặc trưng, nhãn).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from labkit.data import split_train_val          # noqa: E402
from labkit.features import extract_features     # noqa: E402

TRAIN_URL = "https://huggingface.co/api/datasets/tanganke/gtsrb/parquet/default/train/0.parquet"
MIN_BYTES = 150_000_000   # file train đầy đủ ~224 MB; nhỏ hơn mức này là tải dở


def download_train(raw_dir: Path, url: str = TRAIN_URL) -> Path:
    """Tải file parquet ảnh train (bỏ qua nếu đã tải đủ).

    Args:
        raw_dir: thư mục lưu file tải về.
        url: địa chỉ file parquet (mặc định bản ``tanganke/gtsrb`` trên Hugging Face).

    Returns:
        Đường dẫn file parquet.

    Raises:
        RuntimeError: nếu tải thất bại sau 3 lần thử hoặc file tải về nhỏ bất thường.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "train.parquet"
    if dest.exists() and dest.stat().st_size > MIN_BYTES:
        print(f"Đã có {dest} ({dest.stat().st_size / 1e6:.0f} MB), bỏ qua tải.")
        return dest
    tmp = dest.with_suffix(".part")
    for lan in range(1, 4):
        try:
            print(f"Tải {url} (lần {lan}/3) ...")
            t0 = time.time()
            with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as f:
                total = int(resp.headers.get("Content-Length") or 0)
                got = 0
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    pct = f" {100 * got / total:5.1f}%" if total else ""
                    print(f"\r  {got / 1e6:6.1f} MB{pct}  {got / 1e6 / max(time.time() - t0, 1e-6):.1f} MB/s", end="")
            print()
            if tmp.stat().st_size < MIN_BYTES:
                raise RuntimeError("file tải về nhỏ bất thường")
            tmp.replace(dest)
            return dest
        except Exception as e:   # noqa: BLE001 - thử lại với mọi lỗi mạng
            print(f"\n  lỗi: {e}")
            time.sleep(3)
    raise RuntimeError("Không tải được dữ liệu. Kiểm tra mạng rồi chạy lại (file tải dở được tải lại từ đầu).")


def to_images(parquet: Path, size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Đọc parquet, giải mã ảnh và resize về ``size``×``size`` RGB (bilinear).

    Args:
        parquet: file parquet ảnh train.
        size: cạnh ảnh đầu ra (mặc định 32).

    Returns:
        (ảnh uint8 hình (N, size, size, 3), nhãn int64 hình (N,)) theo đúng thứ tự gốc.
    """
    import pandas as pd
    from PIL import Image

    df = pd.read_parquet(parquet)
    n = len(df)
    x = np.empty((n, size, size, 3), dtype=np.uint8)
    for i, b in enumerate(df["image"]):
        x[i] = np.asarray(Image.open(io.BytesIO(b["bytes"])).convert("RGB").resize((size, size), Image.BILINEAR))
        if i % 5000 == 0:
            print(f"\r  giải mã ảnh {i}/{n}", end="")
    print(f"\r  giải mã ảnh {n}/{n}")
    return x, df["label"].to_numpy().astype(np.int64)


def to_features(x_train: np.ndarray, x_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính đặc trưng HOG + lưới màu (1812 số mỗi ảnh) cho train và val.

    Args:
        x_train: ảnh train uint8 hình (N, 32, 32, 3).
        x_val: ảnh val uint8 hình (M, 32, 32, 3).

    Returns:
        (đặc trưng train hình (N, 1812), đặc trưng val hình (M, 1812)), float32.
    """
    return extract_features(x_train), extract_features(x_val)


def _sha(a: np.ndarray, dtype: type) -> str:
    return hashlib.sha256(np.ascontiguousarray(a.astype(dtype)).tobytes()).hexdigest()


def check_manifest(y_train: np.ndarray, is_val: np.ndarray, manifest: Path) -> bool:
    """Đối chiếu nhãn và cách chia với ``data/MANIFEST.json`` (cùng dữ liệu, cùng split với coach).

    Args:
        y_train: nhãn train theo thứ tự gốc.
        is_val: mảng bool của ``split_train_val``.
        manifest: đường dẫn ``MANIFEST.json``.

    Returns:
        True nếu khớp hoàn toàn; False (kèm cảnh báo) nếu khác hoặc thiếu manifest.
    """
    if not manifest.exists():
        print("CẢNH BÁO: không thấy data/MANIFEST.json, bỏ qua đối chiếu.")
        return False
    m = json.loads(manifest.read_text(encoding="utf-8"))
    got = dict(n_train=int((~is_val).sum()), n_val=int(is_val.sum()), n_images=len(y_train),
               sha256_labels=_sha(y_train, np.int16), sha256_is_val=_sha(is_val, np.uint8))
    bad = [k for k, v in got.items() if m.get(k) != v]
    if bad:
        print(f"CẢNH BÁO: dữ liệu KHÁC manifest ở {bad}. Nguồn có thể đã đổi: báo coach trước khi huấn luyện.")
        return False
    print(f"Khớp MANIFEST: train {got['n_train']} / val {got['n_val']}, nhãn và cách chia giống coach.")
    return True


def main() -> None:
    """Chạy toàn bộ năm bước và ghi ``data/images.npz``, ``data/features.npz``."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data", help="thư mục dữ liệu (mặc định: data/)")
    ap.add_argument("--parquet", type=Path, help="dùng file parquet có sẵn, không tải")
    a = ap.parse_args()
    out = a.out
    out.mkdir(exist_ok=True)

    print("[1/5] Tải ảnh train")
    pq = a.parquet or download_train(out / "raw")
    print("[2/5] Giải mã và resize 32×32")
    x, y = to_images(pq)
    print("[3/5] Chia train/val (khối 30 ảnh, phân tầng theo lớp)")
    is_val = split_train_val(y)
    ok = check_manifest(y, is_val, out / "MANIFEST.json")
    print("[4/5] Tính đặc trưng HOG + màu (khoảng 1–2 phút)")
    t0 = time.time()
    f_tr, f_val = to_features(x[~is_val], x[is_val])
    print(f"      {f_tr.shape[1]} đặc trưng, {time.time() - t0:.0f} giây")
    print("[5/5] Ghi data/images.npz và data/features.npz")
    np.savez_compressed(out / "images.npz", X_train=x[~is_val], X_val=x[is_val])
    np.savez_compressed(out / "features.npz", F_train=f_tr, y_train=y[~is_val].astype(np.int16),
                        F_val=f_val, y_val=y[is_val].astype(np.int16))
    print("Xong." + ("" if ok else " (xem cảnh báo ở trên)") + " Tiếp: python check_setup.py")


if __name__ == "__main__":
    main()
