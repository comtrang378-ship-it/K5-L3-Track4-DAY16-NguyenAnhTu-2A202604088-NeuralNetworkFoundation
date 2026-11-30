"""Huấn luyện MLP, seed theo mã số + mã phiên, ghi ``runs.csv`` và các phép kiểm chẩn đoán.

Luồng cơ bản::

    import labkit as L
    L.set_student("SV0123", "MÃ-PHIÊN-DO-COACH-ĐƯA")
    data = L.load_data()
    L.predict(60, "chưa chuẩn hoá nên chắc kém")      # đoán trước
    r = L.run(L.CONFIG_A, "A")                        # chạy, tự ghi runs.csv
    L.viz.report(r)                                   # xem đường cong, đúng/sai, gradient
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .data import DATA_DIR, Dataset, N_CLASSES
from .data import load_data as _load_data
from .model import build_net, init_fingerprint, linear_layers, predict_proba

SEED_SALT = "AI20K-K5-T4-D1:"

# Cấu hình khởi điểm (thí nghiệm A). Học viên sao chép rồi đổi từng thứ một.
CONFIG_A: dict[str, Any] = dict(
    hidden=(128,), activation="relu", optimizer="sgd", lr=0.01, momentum=0.0, nesterov=False,
    weight_decay=0.0, batch_size=128, epochs=10, dropout=0.0, normalize=False,
    scheduler=None, input_noise=0.0, label_smoothing=0.0,
)
_OPTIMIZERS = ("sgd", "adam", "adamw", "rmsprop")
_SCHEDULERS = (None, "cosine", "onecycle")
_TRAIN_EVAL = 3000   # số ảnh train (chọn ngẫu nhiên cố định, vì dữ liệu train xếp theo lớp) dùng đo train accuracy

_state: dict[str, Any] = {"student_id": None, "session_tag": None, "seed": None, "pending": None,
                          "data": None, "log": Path("runs.csv")}


# --------------------------------------------------------------------------- mã số, seed
def student_seed(student_id: str, session_code: str) -> int:
    """Suy seed từ mã số và mã phiên.

    Mã phiên do coach đưa ra đầu buổi lab (không công bố trước) nên không thể huấn luyện sẵn bản nộp.

    Args:
        student_id: mã số học viên (không phân biệt hoa thường).
        session_code: mã phiên do coach công bố (không phân biệt hoa thường).

    Returns:
        Số nguyên trong [0, 2**31) cố định cho cặp (mã phiên, mã số).

    Example:
        >>> student_seed("SV0123", "ABC-42")
        1234567
    """
    h = hashlib.sha256(f"{SEED_SALT}{session_code.strip().upper()}:{student_id.strip().upper()}".encode())
    return int(h.hexdigest()[:8], 16) % (2 ** 31)


def session_tag(session_code: str) -> str:
    """Băm ngắn của mã phiên, lưu trong bài nộp để coach biết bài thuộc phiên nào (không lưu mã gốc).

    Args:
        session_code: mã phiên.

    Returns:
        Chuỗi 8 ký tự hex.
    """
    return hashlib.sha256(f"session:{session_code.strip().upper()}".encode()).hexdigest()[:8]


def set_student(student_id: str, session_code: str) -> int:
    """Khai báo mã số và mã phiên; seed của mọi lần huấn luyện suy ra từ đây.

    Args:
        student_id: mã số học viên, 3-24 ký tự gồm chữ, số, '-' hoặc '_'.
        session_code: mã phiên do coach đưa đầu buổi, 3-24 ký tự gồm chữ, số, '-' hoặc '_'.

    Returns:
        Seed của học viên.

    Raises:
        ValueError: nếu mã số hoặc mã phiên sai định dạng.

    Example:
        >>> set_student("SV0123", "ABC-42")
        Mã số SV0123 · phiên 3f9a1c20 → seed 1194792656
    """
    for nhan, v in (("Mã số", student_id), ("Mã phiên", session_code)):
        if not re.fullmatch(r"[A-Za-z0-9_-]{3,24}", v.strip()):
            raise ValueError(f"{nhan} chỉ gồm chữ, số, '-' hoặc '_' (3-24 ký tự).")
    _state.update(student_id=student_id.strip().upper(), session_tag=session_tag(session_code),
                  seed=student_seed(student_id, session_code))
    print(f"Mã số {_state['student_id']} · phiên {_state['session_tag']} → seed {_state['seed']}")
    return _state["seed"]


def set_log(path: str | Path | None) -> None:
    """Chọn nơi ghi nhật ký các lần chạy.

    Args:
        path: đường dẫn file csv (mặc định ``runs.csv`` ở thư mục làm việc); ``None`` để tắt ghi.
    """
    _state["log"] = None if path is None else Path(path)


def current_student() -> dict[str, Any]:
    """Thông tin học viên hiện tại.

    Returns:
        Dict gồm ``student_id``, ``session_tag``, ``seed``.

    Raises:
        RuntimeError: nếu chưa gọi ``set_student``.
    """
    if _state["seed"] is None:
        raise RuntimeError("Chưa khai báo mã số: gọi set_student('MÃ SỐ', 'MÃ PHIÊN') trước.")
    return {k: _state[k] for k in ("student_id", "session_tag", "seed")}


def current_data() -> Dataset:
    """Dữ liệu nạp gần nhất bằng ``load_data`` (đã đăng ký khi gọi ``run``).

    Returns:
        ``Dataset`` hiện tại.

    Raises:
        RuntimeError: nếu chưa có dữ liệu.
    """
    if _state["data"] is None:
        raise RuntimeError("Chưa có dữ liệu: gọi load_data() rồi truyền vào run(..., data=data).")
    return _state["data"]


# --------------------------------------------------------------------------- kết quả một lần chạy
@dataclass
class Run:
    """Kết quả một lần huấn luyện.

    Attributes:
        tag: mã thí nghiệm (A, B, C...).
        config: cấu hình đầy đủ đã dùng.
        net: mạng đã huấn luyện (chế độ eval).
        mean: trung bình chuẩn hoá (None nếu không chuẩn hoá).
        std: độ lệch chuẩn chuẩn hoá (None nếu không chuẩn hoá).
        seed: seed thực dùng (seed học viên + seed_offset).
        seed_offset: độ lệch seed; bản nộp bắt buộc 0.
        init_hash: dấu vân tay trọng số khởi tạo.
        train_acc: accuracy (%) trên một phần train sau epoch cuối.
        val_acc: accuracy (%) trên val sau epoch cuối.
        seconds: thời gian huấn luyện.
        diverged: True nếu loss thành NaN/vô cực và việc huấn luyện bị dừng.
        step_loss: loss của từng bước cập nhật (iteration), kể cả bước cuối nếu phân kỳ.
        step_grad: chuẩn L2 của gradient trọng số từng lớp Linear ở từng bước (``"L1"``, ``"L2"``...).
        history: theo epoch, các khoá ``train_loss``, ``val_loss``, ``train_acc``, ``val_acc``.
        grad_norms: theo epoch, chuẩn L2 trung bình (qua các bước của epoch) của gradient từng lớp Linear.
        data: dữ liệu đã dùng (để vẽ dự đoán).
    """

    tag: str
    config: dict[str, Any]
    net: torch.nn.Sequential
    mean: np.ndarray | None
    std: np.ndarray | None
    seed: int
    seed_offset: int
    init_hash: str
    train_acc: float
    val_acc: float
    seconds: float
    diverged: bool = False
    step_loss: list[float] = field(default_factory=list)
    step_grad: dict[str, list[float]] = field(default_factory=dict)
    history: dict[str, list[float]] = field(default_factory=dict)
    grad_norms: dict[str, list[float]] = field(default_factory=dict)
    data: Dataset | None = None

    def proba(self, split: str = "val") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Xác suất dự đoán trên một tập.

        Args:
            split: ``"train"`` hoặc ``"val"``.

        Returns:
            Bộ ba (xác suất hình (N, 43), nhãn thật, ảnh gốc).
        """
        f, y, img = self.data.split(split)
        return predict_proba(self.net, self.mean, self.std, f), y, img

    def predict(self, split: str = "val") -> np.ndarray:
        """Lớp dự đoán trên một tập.

        Args:
            split: ``"train"`` hoặc ``"val"``.

        Returns:
            Mảng nhãn dự đoán hình (N,).
        """
        return self.proba(split)[0].argmax(1)


def _random_idx(n: int, k: int, seed: int) -> np.ndarray:
    """Chỉ số ngẫu nhiên cố định (dữ liệu train xếp theo lớp nên không được lấy ``k`` ảnh đầu tiên)."""
    return np.random.RandomState(seed).choice(n, min(k, n), replace=False)


def _norm_cfg(config: dict[str, Any]) -> dict[str, Any]:
    cfg = {**CONFIG_A, **config}
    thieu = [k for k, v in cfg.items() if v is None and k != "scheduler"]
    if thieu:
        raise ValueError(f"Chưa điền giá trị cho: {thieu}. Điền vào ô trước khi chạy.")
    unknown = set(config) - set(CONFIG_A)
    if unknown:
        raise ValueError(f"Khoá cấu hình lạ: {sorted(unknown)}. Hợp lệ: {sorted(CONFIG_A)}")
    cfg["hidden"] = tuple(cfg["hidden"])
    if cfg["optimizer"] not in _OPTIMIZERS:
        raise ValueError(f"optimizer phải thuộc {_OPTIMIZERS}")
    if cfg["scheduler"] not in _SCHEDULERS:
        raise ValueError(f"scheduler phải thuộc {_SCHEDULERS}")
    return cfg


def _standardize_stats(data: Dataset, cfg: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not cfg["normalize"]:
        return None, None
    return data.Ftr.mean(0).astype(np.float32), (data.Ftr.std(0) + 1e-6).astype(np.float32)   # chỉ từ train


def load_data(data_dir: str | Path = DATA_DIR, verbose: bool = True) -> Dataset:
    """Nạp dữ liệu đã chuẩn bị bởi ``scripts/prepare_data.py`` và đăng ký làm dữ liệu mặc định cho ``run``.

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
    ds = _load_data(data_dir, verbose)
    _state["data"] = ds
    return ds


def predict(guess_val_acc: float, note: str) -> None:
    """Khoá dự đoán TRƯỚC khi chạy: accuracy val bạn đoán và lý do ngắn.

    Lần ``run()`` kế tiếp ghi kèm dự đoán này (có dấu thời gian) vào ``runs.csv``.

    Args:
        guess_val_acc: accuracy val bạn đoán, từ 0 đến 100 (%).
        note: lý do ngắn gọn cho dự đoán.

    Raises:
        ValueError: nếu ``guess_val_acc`` là None hoặc ngoài [0, 100].

    Example:
        >>> predict(85, "chuẩn hoá thường tăng mạnh")
    """
    if guess_val_acc is None or not 0 <= float(guess_val_acc) <= 100:
        raise ValueError("Điền GUESS: accuracy val bạn đoán, từ 0 đến 100 (%), trước khi chạy.")
    _state["pending"] = (float(guess_val_acc), note.strip(), time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"Đã khoá dự đoán: val ≈ {guess_val_acc:.1f}% ({note.strip()[:60]})")


def run(config: dict[str, Any], tag: str, data: Dataset | None = None, seed_offset: int = 0,
        quiet: bool = False) -> Run:
    """Huấn luyện một lần, ghi một dòng vào ``runs.csv`` và trả về ``Run``.

    Seed lấy từ ``set_student`` cộng ``seed_offset`` (mặc định 0; bản nộp bắt buộc 0). Nếu chưa gọi
    ``predict()`` trước lần chạy này, dòng nhật ký mang cờ "KHÔNG CÓ DỰ ĐOÁN".

    Args:
        config: các khoá của ``CONFIG_A`` cần đổi (``hidden``, ``activation``, ``optimizer``, ``lr``,
            ``momentum``, ``nesterov``, ``weight_decay``, ``batch_size``, ``epochs``, ``dropout``,
            ``normalize``, ``scheduler``, ``input_noise``, ``label_smoothing``).
        tag: mã thí nghiệm để nhận diện trong nhật ký và hình so sánh (A, B, C...).
        data: kết quả ``load_data()``; mặc định dùng dữ liệu nạp gần nhất.
        seed_offset: cộng vào seed khi muốn đo độ nhiễu theo seed; để 0 cho bản nộp.
        quiet: không in dòng tóm tắt nếu True.

    Returns:
        ``Run`` chứa mạng, accuracy, đường cong và chuẩn gradient từng lớp.

    Raises:
        RuntimeError: nếu chưa ``set_student`` hoặc chưa có dữ liệu.
        ValueError: nếu cấu hình sai (khoá lạ, thiếu giá trị, optimizer/scheduler không hợp lệ).

    Example:
        >>> r = run({**CONFIG_A, "normalize": True, "momentum": 0.9}, "C")
        [C] train 100.0% · val 91.5% · 1 giây
    """
    cur = current_student()
    data = data or current_data()
    _state["data"] = data
    cfg = _norm_cfg(config)
    seed = (cur["seed"] + seed_offset) % (2 ** 31)
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.time()

    mean, std = _standardize_stats(data, cfg)
    prep = (lambda x: (x - mean) / std) if mean is not None else (lambda x: x)
    xt, yt = torch.tensor(prep(data.Ftr)), torch.tensor(data.ytr)
    xv, yv = torch.tensor(prep(data.Fval)), torch.tensor(data.yval)

    net = build_net(xt.shape[1], cfg["hidden"], cfg["dropout"], cfg["activation"])
    init_hash = init_fingerprint(net)
    lins = linear_layers(net)
    opt = _make_optimizer(net, cfg)
    bs, ep = cfg["batch_size"], cfg["epochs"]
    steps = ep * ((len(xt) + bs - 1) // bs)
    sched = None
    if cfg["scheduler"] == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    elif cfg["scheduler"] == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps)

    hist: dict[str, list[float]] = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    gn: dict[str, list[float]] = {f"L{i + 1}": [] for i in range(len(lins))}
    g = torch.Generator().manual_seed(seed)
    ev = torch.tensor(_random_idx(len(xt), _TRAIN_EVAL, 0))
    step_loss: list[float] = []
    step_grad: dict[str, list[float]] = {f"L{i + 1}": [] for i in range(len(lins))}
    diverged = False
    for _ in range(ep):
        net.train()
        order = torch.randperm(len(xt), generator=g)
        tot, nb = 0.0, 0
        gsum = [0.0] * len(lins)
        for k in range(0, len(xt), bs):
            ix = order[k:k + bs]
            xb = xt[ix]
            if cfg["input_noise"]:
                xb = xb + cfg["input_noise"] * torch.randn_like(xb)
            opt.zero_grad()
            loss = F.cross_entropy(net(xb), yt[ix], label_smoothing=cfg["label_smoothing"])
            step_loss.append(loss.item())
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            for i, m in enumerate(lins):
                gnorm = float(m.weight.grad.norm())
                gsum[i] += gnorm
                step_grad[f"L{i + 1}"].append(gnorm)
            opt.step()
            if sched:
                sched.step()
            tot += loss.item()
            nb += 1
        if diverged or nb == 0:
            diverged = True
            break
        net.eval()
        with torch.no_grad():
            lv = net(xv)
            hist["train_loss"].append(tot / nb)
            hist["val_loss"].append(float(F.cross_entropy(lv, yv)))
            hist["val_acc"].append(float((lv.argmax(1) == yv).float().mean()) * 100)
            hist["train_acc"].append(float((net(xt[ev]).argmax(1) == yt[ev]).float().mean()) * 100)
        for i in range(len(lins)):
            gn[f"L{i + 1}"].append(gsum[i] / nb)
    net.eval()
    if hist["val_acc"]:
        train_acc, val_acc = hist["train_acc"][-1], hist["val_acc"][-1]
    else:   # phân kỳ ngay epoch đầu: coi như đoán bừa
        train_acc = val_acc = 100.0 / N_CLASSES
    r = Run(tag, cfg, net, mean, std, seed, seed_offset, init_hash, train_acc, val_acc, time.time() - t0,
            diverged, step_loss, step_grad, hist, gn, data)
    _log(r)
    if not quiet:
        extra = "  (PHÂN KỲ: loss không còn hữu hạn)" if diverged else ""
        print(f"[{tag}] train {r.train_acc:.1f}% · val {r.val_acc:.1f}% · {r.seconds:.0f} giây{extra}")
    return r


def _make_optimizer(net: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    lr, wd = cfg["lr"], cfg["weight_decay"]
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(net.parameters(), lr=lr, momentum=cfg["momentum"], nesterov=cfg["nesterov"],
                               weight_decay=wd)
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    return torch.optim.RMSprop(net.parameters(), lr=lr, momentum=cfg["momentum"], weight_decay=wd)


_CSV_COLS = ["time", "student_id", "session_tag", "seed", "seed_offset", "tag", "pred_val", "pred_note",
             "pred_time", "config", "init_hash", "train_acc", "val_acc", "seconds", "diverged", "history",
             "grad_norms", "torch"]


def _log(r: Run) -> None:
    pend = _state["pending"]
    _state["pending"] = None
    path = _state["log"]
    if path is None:
        return
    cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.config.items()}
    rnd = lambda d: {k: [round(x, 5) for x in v] for k, v in d.items()}   # noqa: E731
    row = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), student_id=_state["student_id"],
               session_tag=_state["session_tag"], seed=r.seed, seed_offset=r.seed_offset, tag=r.tag,
               pred_val=pend[0] if pend else "", pred_note=pend[1] if pend else "KHÔNG CÓ DỰ ĐOÁN",
               pred_time=pend[2] if pend else "", config=json.dumps(cfg), init_hash=r.init_hash,
               train_acc=round(r.train_acc, 2), val_acc=round(r.val_acc, 2), seconds=round(r.seconds, 1),
               diverged=int(r.diverged), history=json.dumps(rnd(r.history)),
               grad_norms=json.dumps(rnd(r.grad_norms)), torch=torch.__version__)
    new = not Path(path).exists()
    with Path(path).open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------- phép kiểm chẩn đoán
def check_step0(config: dict[str, Any], data: Dataset | None = None) -> float:
    """Phép kiểm 1: loss của mạng vừa khởi tạo trên một batch. Mạng chưa biết gì thì loss ≈ ln 43.

    Args:
        config: cấu hình cần kiểm (chỉ dùng kiến trúc và ``normalize``).
        data: dữ liệu; mặc định dữ liệu nạp gần nhất.

    Returns:
        Loss bước 0 (trung bình trên 512 ảnh train chọn ngẫu nhiên theo seed).

    Example:
        >>> check_step0(CONFIG_A)
        loss bước 0 = 3.78   (ln 43 = 3.76)
    """
    data = data or current_data()
    cfg = _norm_cfg(config)
    torch.manual_seed(current_student()["seed"])
    mean, std = _standardize_stats(data, cfg)
    idx = _random_idx(len(data.ytr), 512, current_student()["seed"])
    x = data.Ftr[idx] if mean is None else (data.Ftr[idx] - mean) / std
    net = build_net(x.shape[1], cfg["hidden"], cfg["dropout"], cfg["activation"])
    with torch.no_grad():
        loss = float(F.cross_entropy(net(torch.tensor(x)), torch.tensor(data.ytr[idx])))
    print(f"loss bước 0 = {loss:.2f}   (ln {N_CLASSES} = {np.log(N_CLASSES):.2f})")
    return loss


def overfit_one_batch(config: dict[str, Any], data: Dataset | None = None, n: int = 16, steps: int = 200) -> float:
    """Phép kiểm 2: học thuộc lòng ``n`` ảnh train ngẫu nhiên. Loss phải về gần 0; nếu không, vòng huấn luyện có lỗi.

    Args:
        config: cấu hình cần kiểm (dùng kiến trúc, lr, momentum; dropout bị tắt).
        data: dữ liệu; mặc định dữ liệu nạp gần nhất.
        n: số ảnh của batch nhỏ.
        steps: số bước cập nhật.

    Returns:
        Loss ở bước cuối.

    Example:
        >>> overfit_one_batch(CONFIG_A)
        bước   0: loss 3.7649
        bước  50: loss 0.0489
        bước 199: loss 0.0053
    """
    data = data or current_data()
    cfg = _norm_cfg({**config, "dropout": 0.0})
    torch.manual_seed(current_student()["seed"])
    mean, std = _standardize_stats(data, cfg)
    idx = _random_idx(len(data.ytr), n, current_student()["seed"])
    x = data.Ftr[idx] if mean is None else (data.Ftr[idx] - mean) / std
    net = build_net(x.shape[1], cfg["hidden"], 0.0, cfg["activation"])
    opt = torch.optim.SGD(net.parameters(), lr=cfg["lr"], momentum=cfg["momentum"])
    xb, yb = torch.tensor(x), torch.tensor(data.ytr[idx])
    for s in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(net(xb), yb)
        loss.backward()
        opt.step()
        if s in (0, steps // 4, steps - 1):
            print(f"bước {s:>3}: loss {loss.item():.4f}")
    return loss.item()


def feature_stats(data: Dataset | None = None) -> None:
    """In trung bình và độ lệch chuẩn của các cột đặc trưng.

    Đặc trưng HOG và màu đều không âm, trung bình mỗi cột nằm xa 0 và độ rộng mỗi cột khác nhau:
    đầu vào chưa được "căn giữa" quanh 0 và chưa cùng thang đo.

    Args:
        data: dữ liệu; mặc định dữ liệu nạp gần nhất.
    """
    data = data or current_data()
    f = data.Ftr
    for name, c in (("HOG   (1764 cột)", f[:, :1764]), ("màu   (  48 cột)", f[:, 1764:])):
        m, sd = c.mean(0), c.std(0)
        print(f"{name}: trung bình mỗi cột {m.min():.3f}…{m.max():.3f} · độ lệch chuẩn mỗi cột "
              f"{sd.min():.3f}…{sd.max():.3f}")
