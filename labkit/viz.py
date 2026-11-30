"""Trực quan hoá một lần huấn luyện: đường cong, dự đoán đúng/sai, nhầm lẫn, gradient và chẩn đoán.

Mọi hàm nhận một ``Run`` (kết quả của ``labkit.run``), vẽ một hình rõ ràng bằng một dòng gọi, và trả về
``None`` (hoặc ``Figure`` nếu ``show=False``). ``report(run)`` gọi tất cả cùng lúc để demo nhanh.

Ví dụ::

    r = L.run(L.CONFIG_A, "A")
    L.viz.report(r)                                # chẩn đoán + 4 hình
    L.viz.predictions(r, which="wrong", n=12)      # chỉ xem ảnh bị đoán sai
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .data import CLASS_NAMES, N_CLASSES, Dataset

BLUE, RED, GREEN, AMBER, GREY = "#2e548a", "#c83538", "#2f8f5b", "#d98a1c", "#667085"

# Ngưỡng chẩn đoán (hiệu chỉnh bằng các lần chạy mẫu của lab, xem ``diagnose``)
CHANCE = 100.0 / N_CLASSES          # accuracy khi đoán bừa (≈ 2,3%)
NO_LEARN_ACC = 8.0                  # val accuracy dưới mức này: gần như không học được
UNDERFIT_TRAIN = 85.0               # train accuracy dưới mức này: underfit
OVERFIT_GAP = 12.0                  # train − val (điểm %) từ mức này: overfit
OVERFIT_VAL_LOSS = 1.15             # val loss cuối / val loss thấp nhất vượt mức này: overfit
VANISH_RATIO = 0.05                 # gradient lớp đầu / lớp cuối dưới mức này: biến mất
EXPLODE_NORM = 100.0                # chuẩn gradient của một bước vượt mức này: nổ

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10, "figure.dpi": 100})


def _finish(fig: plt.Figure, show: bool) -> plt.Figure | None:
    fig.tight_layout(h_pad=2.2, w_pad=1.2)
    if show:
        plt.show()
        return None
    return fig


def _title(run: Any) -> str:
    return f"[{run.tag}] val {run.val_acc:.1f}% · train {run.train_acc:.1f}%"


def _grad_stats(run: Any) -> tuple[float, float]:
    """(tỉ lệ gradient lớp đầu / lớp cuối theo trung vị các bước, chuẩn gradient lớn nhất ở mọi bước)."""
    sg = run.step_grad
    keys = sorted(sg, key=lambda k: int(k[1:]))
    allv = [v for k in keys for v in sg[k]]
    biggest = max(allv) if allv else float("nan")
    if len(keys) >= 2 and sg[keys[0]] and sg[keys[-1]]:
        ratio = float(np.median(sg[keys[0]]) / max(np.median(sg[keys[-1]]), 1e-12))
    else:
        ratio = float("nan")
    return ratio, biggest


def diagnose(run: Any, verbose: bool = True) -> dict[str, Any]:
    """Kết luận bằng chữ về lần chạy: khớp dữ liệu và gradient.

    Quy tắc (ngưỡng là hằng số đầu module, hiệu chỉnh bằng các lần chạy mẫu của lab):

    * **phân kỳ**: loss không còn hữu hạn (NaN/vô cực) ở một bước nào đó;
    * **không học được**: val accuracy dưới ``NO_LEARN_ACC`` (gần đoán bừa 2,3%) dù không phân kỳ;
    * **underfit**: train accuracy dưới ``UNDERFIT_TRAIN``: mô hình chưa học đủ ngay trên dữ liệu train;
    * **overfit**: val loss cuối cao hơn mức thấp nhất quá ``OVERFIT_VAL_LOSS`` lần (val loss tăng lại
      trong khi train tiếp tục tốt lên), hoặc train − val ≥ ``OVERFIT_GAP`` điểm;
    * **ổn**: còn lại (train − val vài điểm là bình thường với 43 lớp);
    * gradient **biến mất**: chuẩn gradient lớp đầu nhỏ hơn ``VANISH_RATIO`` lần lớp cuối (trung vị các bước);
    * gradient **nổ**: phân kỳ, hoặc chuẩn gradient của một bước vượt ``EXPLODE_NORM``.

    Args:
        run: kết quả ``labkit.run``.
        verbose: in kết luận ra màn hình nếu True.

    Returns:
        Dict gồm ``fit`` (``"phân kỳ"``, ``"không học được"``, ``"underfit"``, ``"overfit"`` hoặc ``"ổn"``),
        ``gradient`` (``"nổ"``, ``"biến mất"`` hoặc ``"ổn"``), ``gap`` (train − val), ``grad_ratio``,
        ``grad_max`` và ``notes`` (danh sách câu gợi ý).

    Example:
        >>> diagnose(r)["fit"]
        'underfit'
    """
    h, notes = run.history, []
    gap = run.train_acc - run.val_acc
    ratio, biggest = _grad_stats(run)
    if run.diverged:
        fit = "phân kỳ"
        notes.append("Loss thành NaN/vô cực: giảm learning rate 10 lần, bật chuẩn hoá đầu vào.")
    elif not h.get("val_acc") or run.val_acc < NO_LEARN_ACC:
        fit = "không học được"
        notes.append("Val accuracy gần đoán bừa: kiểm tra learning rate, chuẩn hoá đầu vào, độ sâu và hàm kích hoạt.")
    elif run.train_acc < UNDERFIT_TRAIN:
        fit = "underfit"
        notes.append("Train accuracy còn thấp: mô hình chưa học đủ. Thử chuẩn hoá đầu vào, thêm momentum, "
                     "tăng lr (vừa phải), thêm epoch hoặc mạng rộng hơn.")
    else:
        vl = h["val_loss"]
        if vl[-1] > OVERFIT_VAL_LOSS * min(vl) or gap >= OVERFIT_GAP:
            fit = "overfit"
            notes.append("Train tốt hơn val rõ rệt hoặc val loss tăng lại: thử dropout, weight decay, dừng sớm "
                         "hoặc mạng nhỏ hơn.")
        else:
            fit = "ổn"
    if run.diverged or biggest > EXPLODE_NORM:
        grad = "nổ"
        notes.append("Gradient rất lớn: giảm learning rate, bật chuẩn hoá đầu vào, hoặc cắt gradient.")
    elif not np.isnan(ratio) and ratio < VANISH_RATIO:
        grad = "biến mất"
        notes.append("Gradient ở lớp đầu nhỏ hơn rất nhiều lớp cuối: mạng sâu với sigmoid/tanh dễ bị. "
                     "Thử ReLU, mạng nông hơn, hoặc chuẩn hoá đầu vào.")
    else:
        grad = "ổn"
    out = dict(fit=fit, gradient=grad, gap=gap, grad_ratio=ratio, grad_max=biggest, notes=notes)
    if verbose:
        print(_title(run))
        print(f"  Khớp dữ liệu : {fit}   (train − val = {gap:+.1f} điểm)")
        print(f"  Gradient     : {grad}" + ("" if np.isnan(ratio) else f"   (lớp đầu / lớp cuối = {ratio:.3g}; "
                                                                      f"lớn nhất {biggest:.3g})"))
        for n in notes:
            print(f"  Gợi ý        : {n}")
    return out


def samples(data: Dataset, n: int = 40, cols: int = 8, seed: int = 0, show: bool = True) -> plt.Figure | None:
    """Lưới ảnh train ngẫu nhiên kèm tên lớp.

    Args:
        data: kết quả ``load_data``.
        n: số ảnh.
        cols: số cột.
        seed: seed chọn ảnh.
        show: gọi ``plt.show()`` nếu True; nếu False trả về figure.

    Returns:
        ``None`` hoặc ``Figure`` khi ``show=False``.
    """
    rows = int(np.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(1.7 * cols, 1.9 * rows))
    idx = np.random.RandomState(seed).choice(len(data.ytr), n, replace=False)
    for a in ax.ravel():
        a.axis("off")
    for a, i in zip(ax.ravel(), idx):
        a.imshow(data.img_tr[i])
        a.set_title(CLASS_NAMES[data.ytr[i]][:18], fontsize=7)
    return _finish(fig, show)


def _clip(v: list[float], hi: float = 1e4) -> np.ndarray:
    """Giới hạn giá trị loss vào [1e-4, hi] để trục log không bị một giá trị khổng lồ phá hình."""
    return np.clip(np.nan_to_num(np.array(v, dtype=float), nan=hi, posinf=hi), 1e-4, hi)


def _smooth(v: list[float], w: int) -> np.ndarray:
    a = np.array(v, dtype=float)
    if w <= 1 or len(a) < w:
        return a
    return np.convolve(a, np.ones(w) / w, mode="valid")


def curves(run: Any, show: bool = True) -> plt.Figure | None:
    """Đường cong loss và accuracy của train và val theo epoch, để nhận ra overfit/underfit.

    Cách đọc: hai đường train và val cùng thấp = underfit; train tốt mà val dừng hoặc xấu đi (khoảng tô
    đỏ rộng ra, val loss tăng lại) = overfit; loss bùng nổ rồi NaN = lr quá lớn (phân kỳ). Nếu lần chạy
    phân kỳ trước khi xong một epoch, hình vẽ loss theo từng bước.

    Args:
        run: kết quả ``labkit.run``.
        show: gọi ``plt.show()`` nếu True; nếu False trả về figure.

    Returns:
        ``None`` hoặc ``Figure`` khi ``show=False``.

    Example:
        >>> L.viz.curves(r)
    """
    h = run.history
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ne = len(h.get("val_acc", []))
    if run.diverged:   # loss vọt lên rồi NaN: vẽ loss từng bước mới thấy rõ
        sl = run.step_loss
        ax[0].plot(np.arange(1, len(sl) + 1), _clip(sl, 1e30), color=BLUE, label="loss từng bước")
        ax[0].axvline(len(sl), color=RED, ls="--", lw=1.5)
        ax[0].text(len(sl), 0.95, "phân kỳ (NaN) ", color=RED, fontsize=9, ha="right",
                   transform=ax[0].get_xaxis_transform())
        ax[0].set_xlabel("bước cập nhật (iteration)")
        if ne >= 1:
            ep = np.arange(1, ne + 1)
            ax[1].plot(ep, h["train_acc"], color=BLUE, marker="o", ms=3, label="train")
            ax[1].plot(ep, h["val_acc"], color=RED, marker="o", ms=3, label="val")
            ax[1].set_xlabel("epoch (trước khi phân kỳ)")
        else:
            ax[1].text(0.5, 0.5, "phân kỳ trước khi xong\nmột epoch: chưa có accuracy", ha="center",
                       va="center", transform=ax[1].transAxes, color=RED)
    else:
        ep = np.arange(1, ne + 1)
        ax[0].plot(ep, _clip(h["train_loss"]), color=BLUE, marker="o", ms=3, label="train")
        ax[0].plot(ep, _clip(h["val_loss"]), color=RED, marker="o", ms=3, label="val")
        best = int(np.argmin(h["val_loss"]))
        ax[0].axvline(best + 1, color=GREY, ls=":", lw=1)
        ax[0].annotate(f"val loss thấp nhất\nepoch {best + 1}", (best + 1, float(_clip(h["val_loss"])[best])),
                       fontsize=8, xytext=(8, 14), textcoords="offset points", color=GREY)
        ax[0].set_xlabel("epoch")
        ax[1].plot(ep, h["train_acc"], color=BLUE, marker="o", ms=3, label="train")
        ax[1].plot(ep, h["val_acc"], color=RED, marker="o", ms=3, label="val")
        ax[1].fill_between(ep, h["val_acc"], h["train_acc"], color=RED, alpha=0.12, label="khoảng cách")
        ax[1].set_xlabel("epoch")
    ax[1].axhline(CHANCE, color=GREY, ls="--", lw=1)
    ax[1].text(0.99, CHANCE + 1, "đoán bừa", ha="right", fontsize=8, color=GREY, transform=ax[1].get_yaxis_transform())
    ax[0].set(title="loss (cross-entropy, trục log)", yscale="log")
    ax[1].set(title="accuracy (%)", ylim=(0, 102))
    for a in ax:
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8)
    fig.suptitle(f"{_title(run)} · {diagnose(run, verbose=False)['fit']}", fontsize=11)
    return _finish(fig, show)


def predictions(run: Any, split: str = "val", which: str = "both", n: int = 12, cols: int = 6, seed: int = 0,
                show: bool = True) -> plt.Figure | None:
    """Lưới ảnh dự đoán: khung xanh là đúng, khung đỏ là sai, kèm "thật → đoán (xác suất)".

    Args:
        run: kết quả ``labkit.run``.
        split: ``"val"`` hoặc ``"train"``.
        which: ``"both"`` (nửa đúng, nửa sai), ``"correct"`` hoặc ``"wrong"``.
        n: tổng số ảnh hiển thị.
        cols: số cột.
        seed: seed chọn ảnh ngẫu nhiên.
        show: gọi ``plt.show()`` nếu True; nếu False trả về figure.

    Returns:
        ``None`` hoặc ``Figure`` khi ``show=False``.

    Raises:
        ValueError: nếu ``which`` không hợp lệ.

    Example:
        >>> L.viz.predictions(r, which="wrong", n=12)   # chỉ ảnh bị đoán sai
    """
    if which not in ("both", "correct", "wrong"):
        raise ValueError("which phải là 'both', 'correct' hoặc 'wrong'.")
    proba, y, img = run.proba(split)
    pred = proba.argmax(1)
    ok = np.where(pred == y)[0]
    bad = np.where(pred != y)[0]
    rng = np.random.RandomState(seed)
    pick = lambda a, k: rng.choice(a, min(k, len(a)), replace=False) if len(a) else np.array([], dtype=int)  # noqa: E731
    if which == "correct":
        idx = pick(ok, n)
    elif which == "wrong":
        idx = pick(bad, n)
    else:
        idx = np.concatenate([pick(ok, n // 2), pick(bad, n - n // 2)])
    rows = max(1, int(np.ceil(len(idx) / cols)))
    fig, ax = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.9 * rows), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, i in zip(ax.ravel(), idx):
        good = pred[i] == y[i]
        col = GREEN if good else RED
        a.imshow(img[i], interpolation="nearest")
        for s in a.spines.values():
            s.set_visible(True)
            s.set_edgecolor(col)
            s.set_linewidth(3)
        a.set_xticks([])
        a.set_yticks([])
        a.axis("on")
        t = CLASS_NAMES[y[i]][:20] if good else f"{CLASS_NAMES[y[i]][:18]} →\n{CLASS_NAMES[pred[i]][:18]}"
        a.set_title(f"{t}\n(p={proba[i, pred[i]]:.2f})", fontsize=7, color=col)
    acc = 100 * len(ok) / len(y)
    fig.suptitle(f"{_title(run)} · {split}: {len(ok)} đúng / {len(bad)} sai ({acc:.1f}% đúng) · "
                 "khung xanh = đúng, đỏ = sai", fontsize=10)
    return _finish(fig, show)


def confusions(run: Any, split: str = "val", top: int = 8, show: bool = True) -> plt.Figure | None:
    """Các cặp lớp bị nhầm nhiều nhất ("thật → đoán"), cho thấy mô hình lẫn những biển nào.

    Args:
        run: kết quả ``labkit.run``.
        split: ``"val"`` hoặc ``"train"``.
        top: số cặp hiển thị.
        show: gọi ``plt.show()`` nếu True; nếu False trả về figure.

    Returns:
        ``None`` hoặc ``Figure`` khi ``show=False``.

    Example:
        >>> L.viz.confusions(r, top=8)
    """
    proba, y, _ = run.proba(split)
    pred = proba.argmax(1)
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    np.add.at(cm, (y, pred), 1)
    np.fill_diagonal(cm, 0)
    flat = np.dstack(np.unravel_index(np.argsort(cm.ravel())[::-1][:top], cm.shape))[0]
    pairs = [(a, b, cm[a, b]) for a, b in flat if cm[a, b] > 0]
    fig, ax = plt.subplots(figsize=(9, 0.5 * max(len(pairs), 2) + 1.2))
    if pairs:
        labels = [f"{CLASS_NAMES[a][:22]} → {CLASS_NAMES[b][:22]}" for a, b, _ in pairs]
        ax.barh(labels[::-1], [c for *_, c in pairs][::-1], color=RED)
    ax.set(title=f"{_title(run)} · cặp nhầm nhiều nhất ({split})", xlabel="số ảnh")
    return _finish(fig, show)


def per_class(run: Any, split: str = "val", show: bool = True) -> plt.Figure | None:
    """Accuracy theo từng lớp (43 cột); lớp dưới 80% tô đỏ để thấy mô hình yếu ở biển nào.

    Args:
        run: kết quả ``labkit.run``.
        split: ``"val"`` hoặc ``"train"``.
        show: gọi ``plt.show()`` nếu True; nếu False trả về figure.

    Returns:
        ``None`` hoặc ``Figure`` khi ``show=False``.
    """
    proba, y, _ = run.proba(split)
    pred = proba.argmax(1)
    acc = np.array([100 * (pred[y == c] == c).mean() if (y == c).any() else np.nan for c in range(N_CLASSES)])
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.bar(range(N_CLASSES), acc, color=[GREEN if a >= 80 else RED for a in acc])
    zero = [c for c in range(N_CLASSES) if acc[c] == 0]
    ax.scatter(zero, [1.5] * len(zero), marker="x", color=RED, s=22, label=f"{len(zero)} lớp đúng 0%")
    ax.set(title=f"{_title(run)} · accuracy theo lớp ({split}; xanh ≥ 80%, đỏ < 80%)", xlabel="lớp (0-42)",
           ylabel="%", ylim=(0, 100))
    if zero:
        ax.legend(fontsize=8, loc="upper right")
    return _finish(fig, show)


def gradients(run: Any, show: bool = True) -> plt.Figure | None:
    """Chuẩn gradient của từng lớp Linear theo bước cập nhật (trục log) để thấy gradient biến mất hoặc nổ.

    Cách đọc: gradient khỏe mạnh có các lớp cùng bậc độ lớn; lớp đầu thấp hơn lớp cuối hàng chục lần là
    biến mất (lớp đầu gần như không học); đường vọt lên rất cao rồi dừng (phân kỳ) là nổ. Đường mờ là giá trị
    từng bước, đường đậm là trung bình trượt.

    Args:
        run: kết quả ``labkit.run``.
        show: gọi ``plt.show()`` nếu True; nếu False trả về figure.

    Returns:
        ``None`` hoặc ``Figure`` khi ``show=False``.

    Example:
        >>> L.viz.gradients(r)
    """
    sg = run.step_grad
    keys = sorted(sg, key=lambda k: int(k[1:]))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cm = plt.get_cmap("viridis")
    n = max((len(sg[k]) for k in keys), default=0)
    w = max(1, n // 60)
    for i, k in enumerate(keys):
        v = np.clip(np.array(sg[k], dtype=float), 1e-12, None)
        if not len(v):
            continue
        col = cm(i / max(len(keys) - 1, 1))
        ax.plot(np.arange(1, len(v) + 1), v, color=col, alpha=0.18, lw=0.8)
        sm = _smooth(list(v), w)
        ax.plot(np.arange(w, w + len(sm)) if w > 1 else np.arange(1, len(sm) + 1), sm, color=col, lw=2,
                label=k + (" (đầu vào)" if i == 0 else " (ra)" if i == len(keys) - 1 else ""))
    ax.set(yscale="log", xlabel="bước cập nhật (iteration)", ylabel="‖gradient‖ của lớp")
    ax.axhline(EXPLODE_NORM, color=RED, ls="--", lw=1)
    ax.text(0.99, 0.97, "ngưỡng nổ", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=RED)
    if run.diverged:
        ax.axvline(n + 1, color=RED, lw=1.5)
        ax.text(n + 1, 0.05, " NaN", color=RED, transform=ax.get_xaxis_transform())
    d = diagnose(run, verbose=False)
    ax.set_title(f"{_title(run)} · gradient: {d['gradient']}")
    if 0 < len(keys) <= 8:
        ax.legend(fontsize=8)
    return _finish(fig, show)


def report(run: Any, n: int = 12) -> None:
    """Báo cáo nhanh một lần chạy: chẩn đoán bằng chữ, đường cong, ảnh đúng/sai, nhầm lẫn và gradient.

    Args:
        run: kết quả ``labkit.run``.
        n: số ảnh trong lưới dự đoán.

    Example:
        >>> L.viz.report(r)
    """
    diagnose(run)
    curves(run)
    predictions(run, which="both", n=n)
    confusions(run)
    gradients(run)


def load_runs(path: str | Path = "runs.csv") -> list[dict[str, Any]]:
    """Đọc ``runs.csv`` thành danh sách dict, giải mã sẵn đường cong và chuẩn gradient.

    Args:
        path: đường dẫn nhật ký.

    Returns:
        Danh sách dict một dòng mỗi lần chạy; ``history`` và ``grad_norms`` là dict các list số.

    Raises:
        FileNotFoundError: nếu chưa có nhật ký.
    """
    with Path(path).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["history"] = json.loads(r["history"])
        r["grad_norms"] = json.loads(r["grad_norms"])
        r["val_acc"] = float(r["val_acc"])
        r["train_acc"] = float(r["train_acc"])
    return rows


def compare(tags: list[str] | None = None, path: str | Path = "runs.csv", title: str = "",
            show: bool = True, runs: list[Any] | None = None) -> plt.Figure | None:
    """So sánh nhiều lần chạy từ ``runs.csv``: loss train, accuracy val và accuracy val cuối từng lần.

    Dùng để chọn 3 hình trình chiếu cho 3 hiện tượng (underfit, overfit, phân kỳ).

    Args:
        tags: chỉ vẽ các mã thí nghiệm này (mặc định tất cả).
        path: đường dẫn nhật ký.
        title: tiêu đề chung.
        show: gọi ``plt.show()`` nếu True; nếu False trả về figure.
        runs: danh sách ``Run`` để so sánh trực tiếp (bỏ qua ``path``); hữu ích khi tắt ghi nhật ký.

    Returns:
        ``None`` hoặc ``Figure`` khi ``show=False``.

    Example:
        >>> L.viz.compare(tags=["A", "B", "C"], title="A → B → C")
        >>> L.viz.compare(runs=[rA, rB, rC], title="A → B → C")
    """
    if runs is not None:
        rows = [dict(tag=r.tag, history=r.history, val_acc=r.val_acc) for r in runs]
    else:
        rows = load_runs(path)
    if tags:
        rows = [r for r in rows if r["tag"] in tags]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for i, r in enumerate(rows):
        lab = f'{r["tag"]}#{i}'
        ax[0].plot(r["history"].get("train_loss", []), label=lab)
        ax[1].plot(r["history"].get("val_acc", []), label=lab)
    ax[0].set(title="loss huấn luyện", xlabel="epoch", yscale="log")
    ax[1].set(title="accuracy val (%)", xlabel="epoch", ylim=(0, 100))
    ax[1].axhline(90, color=GREY, ls="--", lw=1)
    ax[2].barh([f'{r["tag"]}#{i}' for i, r in enumerate(rows)], [r["val_acc"] for r in rows], color=BLUE)
    ax[2].axvline(90, color=GREY, ls="--", lw=1)
    ax[2].set(title="accuracy val cuối (%)", xlim=(0, 100))
    if len(rows) <= 12:
        ax[0].legend(fontsize=8)
    fig.suptitle(title)
    return _finish(fig, show)
