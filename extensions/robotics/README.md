<div align="center">

# 🦾 🚗 MLP gặp robot: Tay máy & Xe tự lái

**Phần mở rộng tự chọn của Day16.** Cùng một MLP như bài GTSRB, đem thử trên hai bài toán robot thật.<br>
Bạn sẽ thấy nó **gãy ở đâu**, rồi sửa bằng **MDN**, **normalizing flow** và **mô hình lai vật lý**.

![sim](https://img.shields.io/badge/kết_quả-chỉ_mô_phỏng-orange)
![cpu](https://img.shields.io/badge/chạy-CPU_<1_phút-brightgreen)
![torch](https://img.shields.io/badge/PyTorch-notebook-ee4c2c)
![optional](https://img.shields.io/badge/không_tính_điểm-tự_chọn-blue)

</div>

---

## 🧭 Lộ trình

```mermaid
flowchart LR
    A["🧠 MLP từ bài GTSRB"] --> B["🦾 Tay máy 2 khớp<br/>IK: đích → góc khớp"]
    A --> C["🚗 Xe đạp động học<br/>trạng thái → bước kế"]
    B -->|"MSE lấy trung bình<br/>2 nghiệm ❌"| D["🎲 MDN K=2"]
    B --> E["🌊 Normalizing flow<br/>kiểu IKFlow"]
    C -->|"ngoại suy kém<br/>ngoài vùng train ❌"| F["🛞 Lai Pacejka<br/>chỉ học 6 tham số lốp"]
    D --> G(("✅"))
    E --> G
    F --> G
    style A fill:#4c6ef5,color:#fff
    style G fill:#2f9e44,color:#fff
```

| Notebook | Nội dung | Thời gian (CPU) |
|---|---|---|
| [`robot_car_mlp.ipynb`](robot_car_mlp.ipynb) | ① MLP cho IK & động học xe: thấy chỗ gãy | ~5 s |
| [`advanced_mdn_hybrid.ipynb`](advanced_mdn_hybrid.ipynb) | ② MDN · flow · xe động lực học với lốp Pacejka | ~40 s |

---

## 🦾 Phần 1: Tay máy, khi một đích có hai đáp án

Một điểm đích có hai tư thế: **khuỷu lên** và **khuỷu xuống**. Khi train bằng MSE trên cả hai, MLP trả về *trung bình* của chúng, và tư thế trung bình đó không chạm đích.

![MLP lấy trung bình hai nghiệm IK](assets/ik-mlp-average.png)

Hai cách sửa. **MDN** dự đoán một hỗn hợp Gaussian. **Flow** sinh nhiều mẫu tư thế từ nhiễu:

<table>
<tr>
<td width="50%"><img src="assets/ik-mdn.png" alt="MDN"><br><sub><b>MDN K=2</b>: mỗi thành phần bắt một tư thế</sub></td>
<td width="50%"><img src="assets/ik-flow.png" alt="Flow"><br><sub><b>Flow</b>: 200 mẫu chia thành hai cụm</sub></td>
</tr>
</table>

### 📊 Sai số đầu tay (đo qua FK)

| Mô hình | Trung vị | 95% | Chạm đích? |
|---|---:|---:|---|
| MLP + MSE (hai nghiệm) | 10,6 cm | 128,6 cm | ❌ lơ lửng giữa hai tư thế |
| **MDN K=2** | **2,7 cm** | **15,0 cm** | ✅ |
| Flow, lấy mọi mẫu | 11,0 cm | — | ⚠️ còn mẫu lạc |
| **Flow, tốt nhất trong 32 mẫu** | **1,2 cm** | **3,7 cm** | ✅ 89% số đích có mẫu chạm đích (< 5 cm) ở **cả hai** tư thế (tính trên 185/300 đích có cả hai nghiệm trong miền train) |

> **Lưu ý khi đọc bảng.** Đích thử lấy cùng miền với dữ liệu train ($|q_1| \le \pi/2$). Khoảng 40% số đích chỉ có **một** nghiệm nằm trong miền đó, nên trung vị và 95% ở trên trộn hai loại đích. Hiện tượng "MSE lấy trung bình hai tư thế" chỉ xảy ra ở vùng có cả hai nghiệm; ở vùng còn lại, đòi mô hình sinh nghiệm thứ hai là đòi ngoại suy.

---

## 🚗 Phần 2: Xe, khi phải chạy nhanh hơn dữ liệu đã thấy

Mô hình động học (`robot_car_mlp.ipynb`): train với vận tốc **1–10 m/s**, thử tới **20 m/s**.

![MLP ngoại suy kém](assets/car-mlp-extrapolation.png)

Mô hình động lực học có lốp Pacejka (`advanced_mdn_hybrid.ipynb`, Bài B): train **5–15 m/s**, thử tới **30 m/s**. Mô hình **lai** giữ nguyên phương trình xe đạp động lực học và công thức lốp Pacejka. Nó chỉ học **6 số** ($B, C, D$ cho lốp trước và lốp sau):

![Pacejka lai vs MLP](assets/car-pacejka-hybrid.png)

| Mô hình | Số tham số | RMSE Δr ngoài vùng train (vx > 15) |
|---|---:|---:|
| MLP thuần | hàng chục nghìn | 1,58·10⁻² rad/s |
| **Lai Pacejka** | **6** | **6,80·10⁻⁵ rad/s**, tốt hơn khoảng 230 lần |

Tham số lốp học được nằm trong khoảng **±5%** quanh giá trị thật, dù khởi tạo xa.

> 💡 **Bài học:** cấu trúc vật lý là một dạng *inductive bias*. Nó mạnh khi phương trình đúng. Câu hỏi cuối notebook cho bạn thử trường hợp phương trình **sai** ($E \neq 0$).

---

## ▶️ Chạy thử

```bash
pip install -r requirements.txt
jupyter lab extensions/robotics/
```

Hoặc mở trên Colab: **File → Open notebook → GitHub**, dán link repo rồi chọn notebook. Không cần GPU và không cần tải dữ liệu, vì mọi dữ liệu đều được sinh trong notebook.

## 📚 Đọc thêm (đã kiểm tra nguồn)

- C. M. Bishop, *Mixture Density Networks*, NCRG/94/004, Aston University, 1994.
- B. Ames, J. Morgan, G. Konidaris, *IKFlow*, IEEE RA-L 2022, [arXiv:2111.08933](https://arxiv.org/abs/2111.08933).
- N. A. Spielberg et al., *Neural network vehicle models for high-performance automated driving*, Science Robotics 2019, [doi:10.1126/scirobotics.aaw1975](https://doi.org/10.1126/scirobotics.aaw1975).
- *Deep Pacejka Model*, [arXiv:2207.07920](https://arxiv.org/abs/2207.07920).
- *Deep Dynamics*, [arXiv:2312.04374](https://arxiv.org/abs/2312.04374).
- H. B. Pacejka, E. Bakker, *The Magic Formula Tyre Model*, Vehicle System Dynamics, 1992.

---

> ⚠️ **Chỉ là mô phỏng.** Tay máy 2 khớp lý tưởng và xe với tham số giả định. Các con số ở đây **không** phải hiệu năng trên robot hay xe thật. Phần mở rộng này không tính điểm.
